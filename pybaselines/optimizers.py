# -*- coding: utf-8 -*-
"""High level functions for making better use of baseline algorithms.

Functions in this module make use of other baseline algorithms in
pybaselines to provide better results or optimize parameters.

Created on March 3, 2021
@author: Donald Erb

"""

from collections import defaultdict
import itertools
from math import ceil

import numpy as np

from ._algorithm_setup import _Algorithm, _class_wrapper
from ._nd.optimizers import _OptimizersNDMixin
from ._validation import _check_optional_array, _check_scalar
from .utils import _deprecate_kwarg, _get_edges, _sort_array, _wrss, gaussian


class _Optimizers(_Algorithm, _OptimizersNDMixin):
    """A base class for all optimizer algorithms."""

    def collab_pls(self, data, average_dataset=True, method='asls', method_kwargs=None):
        """
        Collaborative Penalized Least Squares (collab-PLS).

        Averages the data or the fit weights for an entire dataset to get more
        optimal results. Uses any Whittaker-smoothing-based or weighted spline algorithm.

        Parameters
        ----------
        data : array-like, shape (M, N)
            An array with shape (M, N) where M is the number of entries in
            the dataset and N is the number of data points in each entry.
        average_dataset : bool, optional
            If True (default) will average the dataset before fitting to get the
            weighting. If False, will fit each individual entry in the dataset and
            then average the weights to get the weighting for the dataset.
        method : str, optional
            A string indicating the Whittaker-smoothing-based or weighted spline method to
            use for fitting the baseline. Default is 'asls'.
        method_kwargs : dict, optional
            A dictionary of keyword arguments to pass to the selected `method` function.
            Default is None, which will use an empty dictionary.

        Returns
        -------
        np.ndarray, shape (M, N)
            An array of all of the baselines.
        dict
            A dictionary with the following items:

            * 'average_weights': numpy.ndarray, shape (N,)
                The weight array used to fit all of the baselines.
            * 'average_alpha': numpy.ndarray, shape (N,)
                Only returned if `method` is 'aspls' or 'pspline_aspls'. The
                `alpha` array used to fit all of the baselines for the
                :meth:`~.Baseline.aspls` or :meth:`~.Baseline.pspline_aspls` methods.
            * 'method_params': dict[str, list]
                A dictionary containing the output parameters for each individual fit.
                Keys will depend on the selected `method` and will have a list of values,
                with each item corresponding to a fit.

        Raises
        ------
        ValueError
            Raised if the input data is not two dimensional.

        Notes
        -----
        If `method` is 'aspls' or 'pspline_aspls', `collab_pls` will also calculate
        the `alpha` array for the entire dataset in the same manner as the weights.

        References
        ----------
        Chen, L., et al. Collaborative Penalized Least Squares for Background
        Correction of Multiple Raman Spectra. Journal of Analytical Methods
        in Chemistry, 2018, 2018.

        """
        return super().collab_pls(
            data, average_dataset=average_dataset, method=method, method_kwargs=method_kwargs
        )

    @_Algorithm._handle_io(skip_sorting=True)
    def optimize_extended_range(self, data, method='asls', side='both', width_scale=0.1,
                                height_scale=1., sigma_scale=1 / 12, min_value=2, max_value=9,
                                step=1, pad_kwargs=None, method_kwargs=None):
        """
        Extends data and finds the best parameter value for the given baseline method.

        Adds additional data to the left and/or right of the input data, and then iterates
        through parameter values to find the value which produces the lowest root mean square
        between the fit in these extended regions and the known extension. Useful for calculating
        the optimum `lam` or `poly_order` value required to optimize other algorithms.

        Parameters
        ----------
        data : array-like, shape (N,)
            The y-values of the measured data, with N data points.
        method : str, optional
            A string indicating the Whittaker smoothing, polynomial, or spline method
            to use for fitting the baseline; can also be 'beads' or 'jbcd'. Default is 'asls'.
        side : {'both', 'left', 'right'}, optional
            The side of the measured data to extend. Default is 'both'.
        width_scale : float, optional
            The number of data points added to each side is ``width_scale * N``. Default
            is 0.1.
        height_scale : float, optional
            The height of the added Gaussian peak(s) is calculated as
            ``height_scale * max(data)``. Default is 1.
        sigma_scale : float, optional
            The sigma value for the added Gaussian peak(s) is calculated as
            ``sigma_scale * width_scale * N``. Default is 1/12, which will make
            the Gaussian span +- 6 sigma, making its total width about half of the
            added length.
        min_value : int or float, optional
            The minimum value for the `lam` or `poly_order` value to use with the
            indicated method. If using a polynomial method, `min_value` must be an
            integer. For all other methods, `min_value` should
            be the exponent to raise to the power of 10 (eg. a `min_value` value of 2
            designates a `lam` value of 10**2). Default is 2.
        max_value : int or float, optional
            The maximum value for the `lam` or `poly_order` value to potentially use with the
            indicated method. If using a polynomial method, `max_value` must be an
            integer. For all other methods, `max_value` should
            be the exponent to raise to the power of 10 (eg. a `max_value` value of 3
            designates a `lam` value of 10**3). Default is 9.
        step : int or float, optional
            The step size for iterating the parameter value from `min_value` to `max_value`.
            If using a polynomial method, `step` must be an integer. For all other methods,
            `step` should be the exponent to raise to the power of 10 (eg. a `step` value of 1
            designates a `lam` value of 10**1). Default is 1.
        pad_kwargs : dict, optional
            A dictionary of options to pass to :func:`.pad_edges` for padding
            the edges of the data when adding the extended left and/or right sections.
            Default is None, which will use an empty dictionary.
        method_kwargs : dict, optional
            A dictionary of keyword arguments to pass to the selected `method` function.
            Default is None, which will use an empty dictionary.

        Returns
        -------
        baseline : numpy.ndarray, shape (N,)
            The baseline calculated with the optimum parameter.
        params : dict
            A dictionary with the following items:

            * 'optimal_parameter': float or int
                The `lam` or `poly_order` value that produced the lowest
                root-mean-squared-error.
            * 'min_rmse': float
                The minimum root-mean-squared-error obtained when using
                the optimal parameter.

                .. deprecated:: 1.2.0
                    The 'min_rmse' key will be removed from the `params`
                    dictionary in pybaselines version 1.4.0 in favor of the new
                    'rmse' key which returns all root-mean-squared-error values.

            * 'rmse': numpy.ndarray, shape (P,)
                The array of the calculated root-mean-squared-error for each
                of the fits.

                .. versionadded:: 1.2.0

            * 'method_params': dict
                A dictionary containing the output parameters for the optimal fit.
                Items will depend on the selected `method`.

        Raises
        ------
        ValueError
            Raised if `side` is not 'left', 'right', or 'both'. Also raised if using a
            non-polynomial method and `min_value`, `max_value`, or `step` is
            greater than 15. Also raised if if `grid_search` is False and `method` is
            a polynomial method.
        TypeError
            Raised if using a polynomial method and `min_value`, `max_value`, or
            `step` is not an integer.

        See Also
        --------
        Baseline.optimize_pls

        Notes
        -----
        Based on the extended range penalized least squares (erPLS) method from [1]_.
        The method proposed by [1]_ was for optimizing lambda only for the aspls
        method by extending only the right side of the spectrum. The method was
        modified by allowing extending either side following [2]_, and for optimizing
        lambda or the polynomial degree for all of the affected algorithms in
        pybaselines.

        It should be noted that the optimal ``lam`` value obtained from
        :meth:`~.Baseline.optimize_extended_range` cannot be directly used for fitting
        other data using the same ``method`` since the optimal ``lam`` value corresponds
        to the padded data; since ``lam`` has a dependence on data size, the optimal ``lam``
        value for fitting non-padded data will be slightly lower than the optimal value
        obtained from :meth:`~.Baseline.optimize_extended_range`.

        The range of values to test is generated using
        ``values = numpy.arange(min_value, max_value, step)``, so `max_value` is likely not
        included in the range of tested values.

        References
        ----------
        .. [1] Zhang, F., et al. An Automatic Baseline Correction Method Based on
            the Penalized Least Squares Method. Sensors, 2020, 20(7), 2015.
        .. [2] Krishna, H., et al. Range-independent background subtraction algorithm
            for recovery of Raman spectra of biological tissue. Journal of Raman
            Spectroscopy. 2012, 43(12), 1884-1894.

        """
        side = side.lower()
        if side not in ('left', 'right', 'both'):
            raise ValueError('side must be "left", "right", or "both"')

        y, optimizer_obj, method_kws = self._setup_optimizer(
            data, method,
            method_param={'beads': 'alpha', 'jbcd': 'beta', None: ('lam', 'poly_order')},
            method_kwargs=method_kwargs, copy_kwargs=True
        )
        poly_fit = optimizer_obj.method_param == 'poly_order'
        # TODO this will be the default behavior starting in v1.5
        # if step is None:
        #    step = 1 if poly_fit else 0.5
        variables = _param_grid(min_value, max_value, step, polynomial_fit=poly_fit)

        added_window = int(self._size * width_scale)
        for key in ('weights', 'alpha'):
            if key in method_kws:
                method_kws[key] = np.pad(
                    method_kws[key],
                    [0 if side == 'right' else added_window, 0 if side == 'left' else added_window],
                    'constant', constant_values=1
                )

        min_x = self.x_domain[0]
        max_x = self.x_domain[1]
        x_range = max_x - min_x
        known_baseline = np.array([])
        fit_x_data = self.x
        fit_data = y
        fit_idx = np.array([], dtype=np.intp)
        lower_bound = upper_bound = 0

        if pad_kwargs is None:
            pad_kwargs = {}

        added_left, added_right = _get_edges(
            _sort_array(y, self._sort_order), added_window, **pad_kwargs
        )
        added_gaussian = gaussian(
            np.linspace(-added_window / 2, added_window / 2, added_window),
            height_scale * abs(y.max()), 0, added_window * sigma_scale
        )
        if side in ('right', 'both'):
            added_x = np.linspace(
                max_x, max_x + x_range * (width_scale / 2), added_window + 1
            )[1:]
            fit_x_data = np.concatenate((fit_x_data, added_x))
            fit_data = np.concatenate((fit_data, added_gaussian + added_right))
            fit_idx = np.arange(-added_window, 0, dtype=np.intp)
            known_baseline = added_right
            upper_bound += added_window
        if side in ('left', 'both'):
            added_x = np.linspace(
                min_x - x_range * (width_scale / 2), min_x, added_window + 1
            )[:-1]
            fit_x_data = np.concatenate((added_x, fit_x_data))
            fit_data = np.concatenate((added_gaussian + added_left, fit_data))
            known_baseline = np.concatenate((added_left, known_baseline))
            lower_bound += added_window
            fit_idx = np.concatenate((np.arange(added_window, dtype=np.intp), fit_idx))

        added_len = 2 * added_window if side == 'both' else added_window
        if self._sort_order is None:
            new_sort_order = None
        else:
            if side == 'right':
                new_sort_order = np.concatenate((
                    self._sort_order, np.arange(self._size, self._size + added_len, dtype=np.intp)
                ), dtype=np.intp)
            elif side == 'left':
                new_sort_order = np.concatenate((
                    np.arange(added_len, dtype=np.intp), self._sort_order + added_len
                ), dtype=np.intp)
            else:
                new_sort_order = np.concatenate((
                    np.arange(added_window, dtype=np.intp),
                    self._sort_order + added_window,
                    np.arange(self._size + added_window, self._size + added_len, dtype=np.intp)
                ), dtype=np.intp)

        new_fitter = optimizer_obj.fitter._override_x(fit_x_data, new_sort_order=new_sort_order)
        data_slice = slice(lower_bound, len(fit_data) - upper_bound)
        baseline_func = getattr(new_fitter, optimizer_obj.method)
        min_sum_squares = np.inf
        best_idx = 0
        sum_squares_tot = np.zeros_like(variables, dtype=float)
        for i, var in enumerate(variables):
            fit_baseline, fit_params = baseline_func(
                fit_data, **{optimizer_obj.method_param: var}, **method_kws
            )
            residual = known_baseline - fit_baseline[fit_idx]
            # just calculate the sum of squares to reduce time from using sqrt for rmse
            sum_squares = residual.dot(residual)
            sum_squares_tot[i] = sum_squares
            if sum_squares < min_sum_squares:
                baseline = fit_baseline[data_slice]
                method_params = fit_params
                best_idx = i
                min_sum_squares = sum_squares

        sum_squares_tot = np.sqrt(sum_squares_tot / added_len)
        # trim method_params items like weights to the length of the original data
        for key, value in method_params.items():
            if (
                isinstance(value, np.ndarray)
                and key != 'tol_history' and len(value) == len(fit_x_data)
            ):
                method_params[key] = value[data_slice]
        params = {
            'optimal_parameter': variables[best_idx], 'min_rmse': sum_squares_tot[best_idx],
            'rmse': sum_squares_tot, 'method_params': method_params
        }
        return baseline, params

    @_Algorithm._handle_io(skip_sorting=True, mask_support=0)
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
        data : array-like, shape (N,)
            The y-values of the measured data, with N data points.
        poly_order : int or Sequence[int, int] or None, optional
            The two polynomial orders to use for fitting. If a single integer is given,
            then will use the input value and one plus the input value. Default is None,
            which will do a preliminary fit using a polynomial of order `estimation_poly_order`
            and then select the appropriate polynomial orders according to [1]_.
        method : {'modpoly', 'imodpoly'}, optional
            The method to use for fitting each polynomial. Default is 'modpoly'.
        weights : array-like, shape (N,), optional
            The weighting array. If None (default), then will be an array with
            size equal to N and all values set to 1.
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
            :meth:`~.Baseline.modpoly` or :meth:`~.Baseline.imodpoly`. These include
            `tol`, `max_iter`, `use_original`, `mask_initial_peaks`, and `num_std`.

        Returns
        -------
        numpy.ndarray, shape (N,)
            The calculated baseline.
        params : dict
            A dictionary with the following items:

            * 'poly_order': numpy.ndarray, shape (2,)
                An array of the two polynomial orders used for the fitting.
            * 'method_params': dict[str, list]
                A dictionary containing the output parameters for each individual fit.
                Keys will depend on the selected `method` and will have a list of values,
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
        weight_array = _check_optional_array(self._size, weights, check_finite=self._check_finite)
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
        weightings = _check_scalar(constrained_weight, 2, True)[0]
        constrained_fractions = _check_scalar(constrained_fraction, 2, True)[0]
        if np.any(constrained_fractions < 0) or np.any(constrained_fractions > 1):
            raise ValueError('constrained_fraction must be between 0 and 1')

        # have to temporarily sort weights to match x- and y-ordering so that left and right edges
        # are correct
        if sort_weights:
            weight_array = _sort_array(weight_array, self._sort_order)

        constrained_weights = weight_array.copy()
        constrained_weights[:ceil(self._size * constrained_fractions[0])] = weightings[0]
        constrained_weights[
            self._size - ceil(self._size * constrained_fractions[1]):
        ] = weightings[1]

        # and now change back to original ordering
        if sort_weights:
            weight_array = _sort_array(weight_array, self._inverted_order)
        constrained_weights = _sort_array(constrained_weights, self._inverted_order)

        params = {
            'poly_order': poly_orders, 'method_params': defaultdict(list)
        }
        # order of inputs is (poly_orders[0], weight_array), (poly_orders[0], constrained_weights),
        # (poly_orders[1], weight_array), (poly_orders[1], constrained_weights)
        baselines = np.empty((4, self._size))
        for i, (p_order, weight) in enumerate(
            itertools.product(poly_orders, (weight_array, constrained_weights))
        ):
            baselines[i], method_params = optimizer_obj.method_call(
                data=y, poly_order=p_order, weights=weight, **method_kws
            )
            for key, value in method_params.items():
                params['method_params'][key].append(value)

        return np.maximum.reduce(baselines), params

    @_deprecate_kwarg(new_name='lam_smooth', old_name='lam', removal_version='1.5.0')
    @_Algorithm._handle_io
    def custom_bc(self, data, method='asls', regions=((None, None),), sampling=1, lam_smooth=None,
                  diff_order=2, method_kwargs=None):
        """
        Customized baseline correction for fine tuned stiffness of the baseline at specific regions.

        Divides the data into regions with variable number of data points and then uses other
        baseline algorithms to fit the truncated data. Regions with less points effectively
        makes the fit baseline more stiff in those regions.

        Parameters
        ----------
        data : array-like, shape (N,)
            The y-values of the measured data, with N data points.
        method : str, optional
            A string indicating the algorithm to use for fitting the baseline; can be any
            non-optimizer algorithm in pybaselines. Default is 'asls'.
        regions : array-like, shape (M, 2), optional
            The two dimensional array containing the start and stop indices for each region of
            interest. Each region is defined as ``data[start:stop]``. Default is ((None, None),),
            which will use all points.
        sampling : int or array-like, optional
            The sampling step size for each region defined in `regions`. If `sampling` is an
            integer, then all regions will use the same index step size; if `sampling` is an
            array-like, its length must be equal to `M`, the first dimension in `regions`.
            Default is 1, which will use all points.
        lam_smooth : float or None, optional
            The value for smoothing the calculated interpolated baseline using Whittaker
            smoothing, in order to reduce the kinks between regions. Default is None, which
            will not smooth the baseline; a value of 0 will also not perform smoothing.

            .. versionchanged:: 1.3.0
                `lam_smooth` was previously named `lam`. Inputting `lam` is deprecated
                and will no longer be allowed in version 1.5.

        diff_order : int, optional
            The difference order used for Whittaker smoothing of the calculated baseline.
            Default is 2.
        method_kwargs : dict, optional
            A dictionary of keyword arguments to pass to the selected `method` function.
            Default is None, which will use an empty dictionary.

        Returns
        -------
        baseline : numpy.ndarray, shape (N,)
            The baseline calculated with the optimum parameter.
        params : dict
            A dictionary with the following items:

            * 'x_fit': numpy.ndarray, shape (P,)
                The truncated x-values used for fitting the baseline.
            * 'y_fit': numpy.ndarray, shape (P,)
                The truncated y-values used for fitting the baseline.
            * 'baseline_fit': numpy.ndarray, shape (P,)
                The truncated baseline before interpolating from `P` points to `N` points.
            * 'method_params': dict
                A dictionary containing the output parameters for the fit using the selected
                `method`.

        Raises
        ------
        ValueError
            Raised if `regions` is not two dimensional, if `sampling` is not the same length
            as `rois.shape[0]`, if any values in `sampling` or `regions` is less than 1, if
            segments in `regions` overlap, or if any value in `regions` is greater than the
            length of the input data.

        Warns
        -----
        DeprecationWarning
            Emitted if the keyword argument `lam` is used instead of `lam_smooth`.

        Notes
        -----
        Uses Whittaker smoothing to smooth the transitions between regions rather than LOESS
        as used in [1]_.

        Uses binning rather than direct truncation of the regions in order to get better
        results for noisy data.

        References
        ----------
        .. [1] Liland, K., et al. Customized baseline correction. Chemometrics and
                Intelligent Laboratory Systems, 2011, 109(1), 51-56.

        """
        y, optimizer_obj, method_kws = self._setup_optimizer(
            data, method, method_kwargs=method_kwargs, copy_kwargs=True
        )
        roi = np.atleast_2d(regions)
        roi_shape = roi.shape
        if len(roi_shape) != 2 or roi_shape[1] != 2:
            raise ValueError('rois must be a two dimensional sequence of (start, stop) values')

        steps = _check_scalar(sampling, roi_shape[0], fill_scalar=True, dtype=np.intp)[0]
        if np.any(steps < 1):
            raise ValueError('all step sizes in "sampling" must be >= 1')

        x_sections = []
        y_sections = []
        x_mask = np.ones(self._shape, dtype=bool)
        last_stop = -1
        include_first = True
        include_last = True
        for (start, stop), step in zip(roi, steps):
            if start is None:
                start = 0
            if stop is None:
                stop = self._size
            if start < last_stop:
                raise ValueError('Sections cannot overlap')
            else:
                last_stop = stop
            if start < 0 or stop < 0:
                raise ValueError('values in regions must be positive')
            elif stop > self._size:
                raise ValueError('values in regions must be less than len(data)')

            sections = (stop - start) // step
            if sections == 0:
                sections = 1  # will create one section using the midpoint
            indices = np.linspace(start, stop, sections + 1, dtype=np.intp)
            for left_idx, right_idx in zip(indices[:-1], indices[1:]):
                if left_idx == 0 and right_idx == 1:
                    include_first = False
                elif right_idx == self._size and left_idx == self._size - 1:
                    include_last = False
                y_sections.append(np.mean(y[left_idx:right_idx]))
                x_sections.append(np.mean(self.x[left_idx:right_idx]))
            x_mask[start:stop] = False

        # ensure first and last indices are included in the fit to avoid edge effects
        if include_first:
            x_mask[0] = True
        if include_last:
            x_mask[-1] = True
        x_sections.extend(self.x[x_mask])
        y_sections.extend(y[x_mask])
        x_fit = np.array(x_sections)
        sort_order = np.argsort(x_fit, kind='mergesort')
        x_fit = x_fit[sort_order]
        y_fit = np.array(y_sections)[sort_order]

        # param sorting will be wrong, but most params that need sorting will have
        # no meaning since they correspond to a truncated dataset
        params = {'x_fit': x_fit, 'y_fit': y_fit}
        new_fitter = optimizer_obj.fitter._override_x(x_fit)
        baseline_fit, params['method_params'] = getattr(new_fitter, optimizer_obj.method)(
            y_fit, **method_kws
        )

        baseline = np.interp(self.x, x_fit, baseline_fit)
        params['baseline_fit'] = baseline_fit
        if lam_smooth is not None and lam_smooth != 0:
            _, _, whittaker_system = self._setup_whittaker(y, lam=lam_smooth, diff_order=diff_order)
            baseline = whittaker_system.solve(baseline, weights=1)

        return baseline, params

    @_Algorithm._handle_io(skip_sorting=True)
    def optimize_pls(self, data, method='arpls', opt_method='V-Curve', min_value=4., max_value=7.,
                     step=0.5, method_kwargs=None, euclidean=False, gcv_scale=1., n_samples=0):
        """
        Optimizes the regularization parameter for penalized least squares methods.

        Uses various optimization metrics to select the optimal `lam` value
        for all Whittaker smoothing or penalized spline methods in pybaselines (or `alpha` for
        :meth:`~.Baseline.beads`).

        Parameters
        ----------
        data : array-like, shape (N,)
            The y-values of the measured data, with N data points.
        method : str, optional
            A string indicating the Whittaker-smoothing or penalized spline method (or `beads`)
            to use for fitting the baseline. Default is 'arpls'.
        opt_method : {'V-Curve', 'L-Curve', 'U-Curve', 'GCV'}, optional
            The optimization method used to optimize the regularization parameter. Supported
            values, and their associated references, are:

            * 'V-Curve' [1]_, [2]_
            * 'L-Curve' [1]_, [3]_, [4]_
            * 'U-Curve' [5]_, [6]_
            * 'GCV' [7]_, [8]_

            Details on each optimization method are in the Notes section below.
        min_value : float, optional
            The minimum value for the regularization parameter to use with the indicated
            method. Should be the exponent to raise to the power of 10 (eg. a `min_value`
            of 2 designates a value of 10**2). Default is 4.
        max_value : float, optional
            The maximum value for the regularization parameter to use with the indicated
            method. Should be the exponent to raise to the power of 10 (eg. a `max_value`
            of 3 designates a value of 10**3). Default is 7.
        step : float, optional
            The step size for iterating the parameter value from `min_value` to `max_value`.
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
            of (`N`, `n_samples`) Rademacher random variables. Only speeds up the edf calculation
            for `method` values that use non-symmetric matrices, such as `drpls` and `aspls`.
            Typical values should be between 100-200.

        Returns
        -------
        baseline : numpy.ndarray, shape (N,)
            The baseline calculated with the optimum parameter.
        params : dict
            A dictionary with the following items:

            * 'optimal_parameter': float
                The regularization parameter value that minimized the computed metric.
            * 'metric': numpy.ndarray, shape (P,)
                The computed metric for each regularization value tested.
            * 'method_params': dict
                A dictionary containing the output parameters for the optimal fit.
                Items will depend on the selected `method`.
            * 'fidelity': numpy.ndarray, shape (P,)
                Only returned if `opt_method` is 'V-Curve', 'L-Curve', or 'U-Curve'. The computed
                non-normalized fidelity term for each regularization value tested. For
                most algorithms within pybaselines, this is equivalent to the weighted residual
                sum of squares (eg. ``sum(weights * (data - baseline)**2)``)
            * 'penalty': numpy.ndarray, shape (P,)
                Only returned if `opt_method` is 'V-Curve', 'L-Curve', or 'U-Curve'. The computed
                non-normalized penalty values for each regularization value tested.
            * 'wrss': numpy.ndarray, shape (P,)
                Only returned if `opt_method` is 'GCV'. The weighted residual sum of
                squares (eg. ``sum(weights * (data - baseline)**2)``) for each `lam` value tested.
            * 'edf': numpy.ndarray, shape (P,)
                Only returned if `opt_method` is 'GCV'. The effective degrees of freedom
                for the linear system for each `lam` value tested.

        Raises
        ------
        ValueError
            Raised if `opt_method` is 'GCV' and the input `gcv_scale` is less than 1, if
            the keyword for the regularization parameter being varied is included in
            `method_kwargs`, or if the specified `opt_method` is not one of the supported methods.
        NotImplementedError
            Raised if `method` is 'beads' and `opt_method` is 'GCV'.

        See Also
        --------
        Baseline.optimize_extended_range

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
        fidelity and penalty terms following [1]_, rather than their square roots as often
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
        Likewise, for ``method='iasls'``, the penalty term from `lam_1` is omitted since its
        gradient with respect to `lam` is assumed to be 0. More advanced optimization varying
        both `lam` and `lam_1` is possible, but not supported within this method.

        Uses a grid search for optimization since the objective functions for all supported
        `opt_method` inputs are typically non-smooth (i.e. many local minima) when performing
        baseline correction, due to the reliance of calculated weights on the input `lam`.
        Scalar minimization using :func:`scipy.optimize.minimize_scalar` was found to
        perform okay in most cases, but it would also not allow some methods like 'U-Curve'
        which requires calculating with all regularization parameter values before computing
        the objective.

        The range of values to test is generated using
        ``values = numpy.arange(min_value, max_value, step)``, so `max_value` is likely not
        included in the range of tested values.

        References
        ----------
        .. [1] Frasso, G., et al. L- and V-curves for optimal smoothing. Statistical Modelling,
            2015, 15(1), 91-111.
        .. [2] Bosten, E., et al. Automated tuning of denoising algorithms for noise removal in
            chromatograms. Journal of Chromatography A, 2023, 1709, 464360.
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

        selected_method = opt_method.lower().replace('-', '_').replace('_', '')
        l_curve_method = selected_method in ('vcurve', 'lcurve', 'ucurve')
        lam_range = _param_grid(
            min_value, max_value, step, polynomial_fit=False, min_size=3 if l_curve_method else 1
        )
        if l_curve_method:
            baseline, params = _optimize_lcurve(
                y, selected_method, optimizer_obj, method_kws, lam_range, euclidean
            )
        elif selected_method == 'gcv':
            baseline, params = _optimize_gcv(
                y, optimizer_obj, method_kws, lam_range, gcv_scale, n_samples
            )
        else:
            raise ValueError(f'{opt_method} is not a supported opt_method input')

        return baseline, params


_optimizers_wrapper = _class_wrapper(_Optimizers)


def _param_grid(min_value, max_value, step, polynomial_fit=False, min_size=1):
    """
    Creates a range of parameters to use for grid optimization.

    Parameters
    ----------
    min_value : int or float
        The minimum parameter value. If `polynomial_fit` is True, `min_value` must be an
        integer. Otherwise, `min_value` should be the exponent to raise to the power of
        10 (eg. a `min_value` value of 2 designates a `lam` value of 10**2).
    max_value : int or float, optional
        The maximum parameter value for the range. If `polynomial_fit` is True, `max_value`
        must be an integer. Otherwise, `min_value` should be the exponent to raise to the
        power of 10 (eg. a `max_value` value of 5 designates a `lam` value of 10**5).
    step : int or float
        If `polynomial_fit` is True, `step` must be an integer. Otherwise, `step` should
        be the exponent to raise to the power of 10 (eg. a `step` value of 1
        designates a `lam` value of 10**1).
    polynomial_fit : bool, optional
        Whether the parameters define polynomial degrees. Default is False.
    min_size : int, optional
        The minimum number of parameters defined by `min_value`, `max_value`, and `step`.

    Returns
    -------
    values : numpy.ndarray
        The range of parameters.

    Raises
    ------
    TypeError
        Raised if using a polynomial method and `min_value`, `max_value`, or
        `step` is not an integer.
    ValueError
        Raised if using a non-polynomial method and `min_value`,
        `max_value`, or `step` is greater than 15. Also raised if `min_value`
        if greater than 'max_value`, or if `polynomial_fit` is True and
        `min_value` less than 0. Also raised if the calculated `values` has less
        than `min_size` elements.

    Notes
    -----
    The complete range of values for the grid is generated using
    ``numpy.arange(min_value, max_value, step)``, so `max_value` is likely not included.

    No warning is emitted if `values` is only a single item (as long as has more than
    `min_size` items) so that users can use other minimization methods rather than relying
    on the provided grid minimization.

    """
    if polynomial_fit:
        if any(not isinstance(val, int) for val in (min_value, max_value, step)):
            raise TypeError((
                'min_value, max_value, and step must all be integers when'
                ' using a polynomial method'
            ))
        elif min_value < 0:
            raise ValueError('min_value must be > 0')
    else:
        if any(val > 15 for val in (min_value, max_value, step)):
            raise ValueError((
                'min_value, max_value, and step should be the power of 10 to use '
                '(eg. min_value=2 denotes 10**2), not the actual "lam" value, and '
                'thus should not be greater than 15'
            ))
    if step < 0:
        raise ValueError('step must be >= 0')
    elif max_value < min_value:
        raise ValueError('max_value must be >= min_value')

    if step == 0 or min_value == max_value:
        single_value = True
    else:
        single_value = False
        if polynomial_fit:
            values = np.arange(min_value, max_value, step)
        else:
            # explicitly set float dtype so that input dtypes are uninportant for arange step size
            values = 10.**np.arange(min_value, max_value, step, dtype=float)
        # double check that values has at least two items; otherwise skip the optimization
        if values.size < 2:
            single_value = True

    if single_value:
        values = np.array([min_value])
        if not polynomial_fit:
            values = 10.**values

    if values.size < min_size:
        raise ValueError((
            f'the selected optimization method requires at least {min_size} values to test, but '
            f'the input parameters only generated {values.size} values'
        ))

    return values


def _optimize_lcurve(y, opt_method, optimizer_obj, method_kws, lam_range, euclidean):
    """
    Performs L-curve optimization based on the fit fidelity and penalty.

    Parameters
    ----------
    y : numpy.ndarray, shape (N,)
        The data to fit.
    opt_method : str
        A string denoting the L-curve-based method to use. Should already be normalized.
        Supported values, and their associated references, are:

            * 'vcurve' [1]_
            * 'lcurve' [1]_, [2]_, [3]_
            * 'ucurve' [4]_, [5]_

    optimizer_obj : _OptimizerHelper
        The object containing the fitting object to use and all relevant fields
        for calling the baseline method.
    method_kws : dict
        A dictionary of keyword arguments to pass to the baseline method.
    lam_range : numpy.ndarray, shape (P,)
        The array of `lam` (or `alpha` for `beads`) values to sample.
    euclidean : bool, optional
        Only used if `opt_method` is 'ucurve'. If False (default), the optimization metric
        is the minimum of the sum of the normalized fidelity and penalty values [4]_, which is
        equivalent to the minimum graph distance from the origin. If True, the metric is the
        Euclidean distance from the origin, similar to [3]_ and [5]_.

    Returns
    -------
    baseline : numpy.ndarray, shape (N,)
        The baseline calculated with the optimum parameter.
    params : dict
        A dictionary with the following items:

        * 'optimal_parameter': float
            The `lam` value that minimized the computed metric.
        * 'metric': numpy.ndarray, shape (P,)
            The computed metric for each `lam` value tested.
        * 'method_params': dict
            A dictionary containing the output parameters for the optimal fit.
            Items will depend on the selected `method`.
        * 'fidelity': numpy.ndarray, shape (P,)
            The computed non-normalized fidelity term for each `lam` value tested. For
            most algorithms within pybaselines, this is equivalent to the weighted residual
            sum of squares (eg. ``sum(weights * (data - baseline)**2)``)
        * 'penalty': numpy.ndarray, shape (P,)
            The computed non-normalized penalty values for each `lam` value tested.

    References
    ----------
    .. [1] Frasso, G., et al. L- and V-curves for optimal smoothing. Statistical Modelling, 2015,
        15(1), 91-111.
    .. [2] Hansen, P.C., et al. An adaptive pruning algorithm for the discrete L-curve criterion.
        Journal of Computational and Applied Mathematics, 2007, 198, 483-492.
    .. [3] Belge, M., et al. Efficient determination of multiple regularization parameters in a
        generalized L-curve framework. Inverse Problems, 2002, 18, 1161-1183.
    .. [4] Park, A., et al. Automatic Selection of Optimal Parameter for Baseline Correction using
        Asymmetrically Reweighted Penalized Least Squares. Journal of the Institute of
        Electronics and Information Engineers, 2016, 53(3), 124-131.
    .. [5] Andriyana, Y., et al. P-splines quantile regression estimation in varying coefficient
        models. TEST, 2014, 23(1), 153-194.

    """
    method_signature = optimizer_obj.method_signature.parameters
    spline_fit = 'spline_degree' in method_signature

    using_drpls = 'drpls' in optimizer_obj.method
    using_beads = optimizer_obj.method == 'beads'
    if not using_beads:
        # some methods have different defaults, so have to inspect them
        diff_order = method_kws.get('diff_order', method_signature['diff_order'].default)

    n_lams = len(lam_range)
    penalty = np.empty(n_lams)
    fidelity = np.empty(n_lams)
    for i, lam in enumerate(lam_range):
        fit_baseline, fit_params = optimizer_obj.method_call(
            y, **{optimizer_obj.method_param: lam}, **method_kws
        )
        if using_beads:
            fit_penalty = sum(fit_params['penalty'])
            fit_fidelity = fit_params['fidelity']
        else:
            if spline_fit:
                penalized_object = fit_params['result'].tck[1]  # the spline coefficients
            else:
                # have to ensure sort order of the fit baseline since
                # diff(y_ordered) != diff(y_disordered); spline coefficients are always
                # sorted since they correspond to sorted x-values
                penalized_object = _sort_array(fit_baseline, optimizer_obj.fitter._sort_order)

            # Park, et al. multiplied the penalty by lam (Equation 8), but I think that may have
            # been a typo since it otherwise favors low lam values and does not produce a
            # penalty plot shown in Figure 4 in the Park, et al. reference. Also all other
            # L-curve-based papers omit lam from the penalty term
            fit_penalty = _wrss(np.diff(penalized_object, diff_order))
            fit_fidelity = _wrss(y - fit_baseline, fit_params.get('weights', None))
            if using_drpls:
                if spline_fit:  # still need to sort the baseline
                    sorted_baseline = _sort_array(fit_baseline, optimizer_obj.fitter._sort_order)
                else:
                    sorted_baseline = penalized_object
                # TODO need to revisit this; should the additional residual penalty be
                # fidelity or penalty? The penalty is technically independent of lam, so
                # fidelity makes more sense
                fit_fidelity += _wrss(np.diff(sorted_baseline, 1))

        penalty[i] = fit_penalty
        fidelity[i] = fit_fidelity

    # add fidelity and penalty to params before further processing
    params = {'fidelity': fidelity, 'penalty': penalty}
    if opt_method == 'ucurve':
        penalty = (penalty - penalty.min()) / max(np.ptp(penalty), np.finfo(float).eps)
        fidelity = (fidelity - fidelity.min()) / max(np.ptp(fidelity), np.finfo(float).eps)
        if euclidean:
            metric = np.sqrt(fidelity**2 + penalty**2)
        else:  # graph distance from the origin, ie. only travelling along x and y axes
            metric = fidelity + penalty
    else:
        # use gradient instead of finite difference for V-curve so metric and tested
        # values are the same size, and also matches 2D implementation
        step = np.log10(lam_range[1] / lam_range[0])
        # using edge_order=2 typically produces larger values on the edges -> reduces chance edges
        # are accidentally selected as minima
        penalty_diff = np.gradient(np.log10(penalty), step, edge_order=2)
        fidelity_diff = np.gradient(np.log10(fidelity), step, edge_order=2)
        if opt_method == 'vcurve':
            metric = np.sqrt(penalty_diff**2 + fidelity_diff**2)
        else:
            penalty_diff2 = np.gradient(penalty_diff, step, edge_order=2)
            fidelity_diff2 = np.gradient(fidelity_diff, step, edge_order=2)
            # metric is the negative curvature of the line with x,y = fidelity,penalty; negative
            # so that all metrics are minimized; the equation is slightly different (ignoring
            # the negative) than sometimes shown since it's often defined with
            # x,y = sqrt(fidelity),sqrt(penalty), but that just introduces a factor of 2
            # within the curvature equation and still gives the same maximum index;
            # NOTE less noisy to use gradients rather than interpolating cubic splines for
            # large steps, but can have spurious values for small steps; using splines is a
            # bit more opinionated though, so leave it to users
            metric = -(
                (fidelity_diff * penalty_diff2 - penalty_diff * fidelity_diff2)
                / np.maximum((penalty_diff**2 + fidelity_diff**2)**(3 / 2), np.finfo(float).eps)
            )

    best_lam = lam_range[np.argmin(metric)]
    baseline, best_params = optimizer_obj.method_call(
        y, **{optimizer_obj.method_param: best_lam}, **method_kws
    )
    params.update({'optimal_parameter': best_lam, 'metric': metric, 'method_params': best_params})

    return baseline, params


def _optimize_gcv(y, optimizer_obj, method_kws, lam_range, gcv_scale, n_samples):
    """
    Optimizes the regularization coefficient using generalized cross validation (GCV).

    Parameters
    ----------
    y : numpy.ndarray, shape (N,)
        The data to fit.
    optimizer_obj : _OptimizerHelper
        The object containing the fitting object to use and all relevant fields
        for calling the baseline method.
    method_kws : dict
        A dictionary of keyword arguments to pass to the baseline method.
    lam_range : numpy.ndarray, shape (P,)
        The array of `lam` (or `alpha` for `beads`) values to sample.
    gcv_scale : float, optional
        The multiplier on the effective degrees of freedom
        (edf) for the modified generalized cross validation (mGCV) criteria. A value of
        1 (default) defines normal GCV, while higher values of `gcv_scale` stabilize the
        scores to make a single, global minimum value more likely. For smoothing, [1]_
        suggests using a value of 1.3 if ``len(data)`` is less than 100, otherwise 2; for
        baseline correction, larger values up to 5 or 10 empirically provide suitable results.
    n_samples : int, optional
        If 0 (default), will calculate the effective
        degrees of freedom (edf) using the analytical trace. Otherwise, will use stochastic
        trace estimation with a matrix of (`N`, `n_samples`) Rademacher random variables. Only
        speeds up the edf calculation for `method` values that use non-symmetric matrices,
        such as `drpls` and `aspls`.

    Returns
    -------
    baseline : numpy.ndarray, shape (N,)
        The baseline calculated with the optimum parameter.
    params : dict
        A dictionary with the following items:

        * 'optimal_parameter': float
            The `lam` value that minimized the computed metric.
        * 'metric': numpy.ndarray, shape (P,)
            The computed metric for each `lam` value tested.
        * 'method_params': dict
            A dictionary containing the output parameters for the optimal fit.
            Items will depend on the selected `method`.
        * 'wrss': numpy.ndarray, shape (P,)
            The weighted residual sum of squares (eg. ``sum(weights * (data - baseline)**2)``)
            for each `lam` value tested.
        * 'edf': numpy.ndarray, shape (P,)
            The effective degrees of freedom for the linear system for each `lam` value tested.

    Raises
    ------
    ValueError
        Raised if `gcv_scale` is less than 1.
    NotImplementedError
        Raised if using `beads` as the baseline correction method.

    References
    ----------
    .. [1] Lukas, M., et al. Practical use of robust GCV and modified GCV for spline
            smoothing. Computational Statistics, 2016, 31, 269-289.

    Wei, J., et al. Two-stage iteratively reweighted smoothing splines for baseline correction.
    Chemometrics and Intelligent Laboratory Systems, 2022, 227, 104606.

    Eilers, P. A Perfect Smoother. Analytical Chemistry, 2003, 75(14), 3631-3636.

    """
    if gcv_scale is None:
        # selection of gcv_scale based on https://doi.org/10.1007/s00180-015-0577-7
        gcv_scale = 1.3 if optimizer_obj.fitter._size < 100 else 2.
    else:
        if gcv_scale < 1:
            raise ValueError('gcv_scale must be >= 1')

    if optimizer_obj.method == 'beads':  # only supported for L-curve-based optimization options
        raise NotImplementedError(
            'optimize_pls does not support the beads method for GCV opt_method'
        )

    n_lams = len(lam_range)
    min_metric = np.inf
    metrics = np.empty(n_lams)
    traces = np.empty(n_lams)
    wrss = np.empty(n_lams)
    for i, lam in enumerate(lam_range):
        fit_baseline, fit_params = optimizer_obj.method_call(
            y, **{optimizer_obj.method_param: lam}, **method_kws
        )

        trace = fit_params['result'].edf(n_samples)
        fit_wrss = _wrss(y - fit_baseline, fit_params['weights'])
        size = (fit_params['weights'] > 0).sum()
        # GCV = (1/N) * RSS / (1 - gcv_scale * trace / N)**2
        # == RSS * N / (N - gcv_scale * trace)**2
        # Note that some papers use different terms for fidelity (eg. RSS / N vs just RSS),
        # within the actual minimized equation, but both Woltring
        # (https://doi.org/10.1016/0141-1195(86)90098-7) and Eilers
        # (https://doi.org/10.1021/ac034173t) use the same GCV score
        # formulation for penalized splines and Whittaker smoothing, respectively (using a
        # fidelity term of just RSS), so this should be correct
        metric = fit_wrss * size / (max(size - gcv_scale * trace, 1e-12))**2

        if metric < min_metric:
            min_metric = metric
            best_lam = lam
            baseline = fit_baseline
            best_params = fit_params

        metrics[i] = metric
        traces[i] = trace
        wrss[i] = fit_wrss

    params = {
        'optimal_parameter': best_lam, 'metric': metrics, 'edf': traces,
        'wrss': wrss, 'method_params': best_params
    }

    return baseline, params


@_optimizers_wrapper
def collab_pls(data, average_dataset=True, method='asls', method_kwargs=None, x_data=None):
    """
    Collaborative Penalized Least Squares (collab-PLS).

    Averages the data or the fit weights for an entire dataset to get more
    optimal results. Uses any Whittaker-smoothing-based or weighted spline algorithm.

    Parameters
    ----------
    data : array-like, shape (M, N)
        An array with shape (M, N) where M is the number of entries in
        the dataset and N is the number of data points in each entry.
    average_dataset : bool, optional
        If True (default) will average the dataset before fitting to get the
        weighting. If False, will fit each individual entry in the dataset and
        then average the weights to get the weighting for the dataset.
    method : str, optional
        A string indicating the Whittaker-smoothing-based or weighted spline method to
        use for fitting the baseline. Default is 'asls'.
    method_kwargs : dict, optional
        A dictionary of keyword arguments to pass to the selected `method` function.
        Default is None, which will use an empty dictionary.
    x_data : array-like, shape (N,), optional
        The x values for the data. Not used by most Whittaker-smoothing algorithms.

    Returns
    -------
    baselines : np.ndarray, shape (M, N)
        An array of all of the baselines.
    params : dict
        A dictionary with the following items:

        * 'average_weights': numpy.ndarray, shape (N,)
            The weight array used to fit all of the baselines.
        * 'average_alpha': numpy.ndarray, shape (N,)
            Only returned if `method` is 'aspls' or 'pspline_aspls'. The
            `alpha` array used to fit all of the baselines for the
            :meth:`~.Baseline.aspls` or :meth:`~.Baseline.pspline_aspls` methods.
        * 'method_params': dict[str, list]
            A dictionary containing the output parameters for each individual fit.
            Keys will depend on the selected method and will have a list of values,
            with each item corresponding to a fit.

    Notes
    -----
    If `method` is 'aspls' or 'pspline_aspls', `collab_pls` will also calculate
    the `alpha` array for the entire dataset in the same manner as the weights.

    References
    ----------
    Chen, L., et al. Collaborative Penalized Least Squares for Background
    Correction of Multiple Raman Spectra. Journal of Analytical Methods
    in Chemistry, 2018, 2018.

    """


@_optimizers_wrapper
def optimize_extended_range(data, x_data=None, method='asls', side='both', width_scale=0.1,
                            height_scale=1., sigma_scale=1. / 12., min_value=2, max_value=9,
                            step=1, pad_kwargs=None, method_kwargs=None):
    """
    Extends data and finds the best parameter value for the given baseline method.

    Adds additional data to the left and/or right of the input data, and then iterates
    through parameter values to find the best fit. Useful for calculating the optimum
    `lam` or `poly_order` value required to optimize other algorithms.

    Parameters
    ----------
    data : array-like, shape (N,)
        The y-values of the measured data, with N data points.
    x_data : array-like, shape (N,), optional
        The x-values of the measured data. Default is None, which will create an
        array from -1 to 1 with N points.
    method : str, optional
        A string indicating the Whittaker-smoothing-based, polynomial, or spline method
        to use for fitting the baseline. Default is 'asls'.
    side : {'both', 'left', 'right'}, optional
        The side of the measured data to extend. Default is 'both'.
    width_scale : float, optional
        The number of data points added to each side is `width_scale` * N. Default
        is 0.1.
    height_scale : float, optional
        The height of the added Gaussian peak(s) is calculated as
        `height_scale` * max(`data`). Default is 1.
    sigma_scale : float, optional
        The sigma value for the added Gaussian peak(s) is calculated as
        `sigma_scale` * `width_scale` * N. Default is 1/12, which will make
        the Gaussian span +- 6 sigma, making its total width about half of the
        added length.
    min_value : int or float, optional
        The minimum value for the `lam` or `poly_order` value to use with the
        indicated method. If using a polynomial method, `min_value` must be an
        integer. If using a Whittaker-smoothing-based method, `min_value` should
        be the exponent to raise to the power of 10 (eg. a `min_value` value of 2
        designates a `lam` value of 10**2).
        Default is 2.
    max_value : int or float, optional
        The maximum value for the `lam` or `poly_order` value to use with the
        indicated method. If using a polynomial method, `max_value` must be an
        integer. If using a Whittaker-smoothing-based method, `max_value` should
        be the exponent to raise to the power of 10 (eg. a `max_value` value of 3
        designates a `lam` value of 10**3).
        Default is 8.
    step : int or float, optional
        The step size for iterating the parameter value from `min_value` to `max_value`.
        If using a polynomial method, `step` must be an integer.
    pad_kwargs : dict, optional
        A dictionary of options to pass to :func:`.pad_edges` for padding
        the edges of the data when adding the extended left and/or right sections.
        Default is None, which will use an empty dictionary.
    method_kwargs : dict, optional
        A dictionary of keyword arguments to pass to the selected `method` function.
        Default is None, which will use an empty dictionary.

    Returns
    -------
    baseline : numpy.ndarray, shape (N,)
        The baseline calculated with the optimum parameter.
    method_params : dict
        A dictionary with the following items:

        * 'optimal_parameter': int or float
            The `lam` or `poly_order` value that produced the lowest
            root-mean-squared-error.
        * 'min_rmse': float
            The minimum root-mean-squared-error obtained when using
            the optimal parameter.
        * 'method_params': dict
            A dictionary containing the output parameters for the optimal fit.
            Items will depend on the selected method.

    Raises
    ------
    ValueError
        Raised if `side` is not 'left', 'right', or 'both'.
    TypeError
        Raised if using a polynomial method and `min_value`, `max_value`, or
        `step` is not an integer.
    ValueError
        Raised if using a Whittaker-smoothing-based method and `min_value`,
        `max_value`, or `step` is greater than 100.

    Notes
    -----
    Based on the extended range penalized least squares (erPLS) method from [1]_.
    The method proposed by [1]_ was for optimizing lambda only for the aspls
    method by extending only the right side of the spectrum. The method was
    modified by allowing extending either side following [2]_, and for optimizing
    lambda or the polynomial degree for all of the affected algorithms in
    pybaselines.

    References
    ----------
    .. [1] Zhang, F., et al. An Automatic Baseline Correction Method Based on
           the Penalized Least Squares Method. Sensors, 2020, 20(7), 2015.
    .. [2] Krishna, H., et al. Range-independent background subtraction algorithm
           for recovery of Raman spectra of biological tissue. Journal of Raman
           Spectroscopy. 2012, 43(12), 1884-1894.

    """


def _determine_polyorders(y, poly_order, weights, fit_function, fitter, **fit_kwargs):
    """
    Selects the appropriate polynomial orders based on the baseline-to-signal ratio.

    Parameters
    ----------
    y : numpy.ndarray
        The array of y-values.
    poly_order : int
        The polynomial order for fitting.
    weights : numpy.ndarray
        The weight array for fitting.
    fit_function : Callable
        The function to use for the polynomial fit.
    fitter : _Algorithm
        The object used for fitting.
    **fit_kwargs
        Additional keyword arguments to pass to `fit_function`.

    Returns
    -------
    orders : numpy.ndarray, shape (2,)
        The two polynomial orders to use based on the baseline to signal
        ratio according to the reference.

    References
    ----------
    Cao, A., et al. A robust method for automated background subtraction
    of tissue fluorescence. Journal of Raman Spectroscopy, 2007, 38, 1199-1205.

    """
    baseline = fit_function(y, poly_order=poly_order, weights=weights, **fit_kwargs)[0]
    signal = y - baseline
    if fitter.mask is not None:
        fit_mask = np.logical_not(fitter.mask)
        baseline = baseline[fit_mask]
        signal = signal[fit_mask]
    baseline_to_signal = (baseline.max() - baseline.min()) / (signal.max() - signal.min())
    # Table 2 in reference
    if baseline_to_signal < 0.2:
        orders = (1, 2)
    elif baseline_to_signal < 0.75:
        orders = (2, 3)
    elif baseline_to_signal < 8.5:
        orders = (3, 4)
    elif baseline_to_signal < 55:
        orders = (4, 5)
    elif baseline_to_signal < 240:
        orders = (5, 6)
    elif baseline_to_signal < 517:
        orders = (6, 7)
    else:
        orders = (6, 8)  # not a typo, use 6 and 8 rather than 7 and 8

    return np.array(orders)


@_optimizers_wrapper
def adaptive_minmax(data, x_data=None, poly_order=None, method='modpoly',
                    weights=None, constrained_fraction=0.01, constrained_weight=1e5,
                    estimation_poly_order=2, method_kwargs=None):
    """
    Fits polynomials of different orders and uses the maximum values as the baseline.

    Each polynomial order fit is done both unconstrained and constrained at the
    endpoints.

    Parameters
    ----------
    data : array-like, shape (N,)
        The y-values of the measured data, with N data points.
    x_data : array-like, shape (N,), optional
        The x-values of the measured data. Default is None, which will create an
        array from -1 to 1 with N points.
    poly_order : int or Sequence[int, int] or None, optional
        The two polynomial orders to use for fitting. If a single integer is given,
        then will use the input value and one plus the input value. Default is None,
        which will do a preliminary fit using a polynomial of order `estimation_poly_order`
        and then select the appropriate polynomial orders according to [3]_.
    method : {'modpoly', 'imodpoly'}, optional
        The method to use for fitting each polynomial. Default is 'modpoly'.
    weights : array-like, shape (N,), optional
        The weighting array. If None (default), then will be an array with
        size equal to N and all values set to 1.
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
        Additional keyword arguments to pass to :meth:`~.Baseline.modpoly` or
        :meth:`~.Baseline.imodpoly`. These include `tol`, `max_iter`, `use_original`,
        `mask_initial_peaks`, and `num_std`.

    Returns
    -------
    numpy.ndarray, shape (N,)
        The calculated baseline.
    params : dict
        A dictionary with the following items:

        * 'weights': numpy.ndarray, shape (N,)
            The weight array used for fitting the data.
        * 'constrained_weights': numpy.ndarray, shape (N,)
            The weight array used for the endpoint-constrained fits.
        * 'poly_order': numpy.ndarray, shape (2,)
            An array of the two polynomial orders used for the fitting.
        * 'method_params': dict[str, list]
            A dictionary containing the output parameters for each individual fit.
            Keys will depend on the selected method and will have a list of values,
            with each item corresponding to a fit.

    References
    ----------
    .. [3] Cao, A., et al. A robust method for automated background subtraction
           of tissue fluorescence. Journal of Raman Spectroscopy, 2007, 38,
           1199-1205.

    """


@_optimizers_wrapper
def custom_bc(data, x_data=None, method='asls', regions=((None, None),), sampling=1,
              lam_smooth=None, diff_order=2, method_kwargs=None):
    """
    Customized baseline correction for fine tuned stiffness of the baseline at specific regions.

    Divides the data into regions with variable number of data points and then uses other
    baseline algorithms to fit the truncated data. Regions with less points effectively
    makes the fit baseline more stiff in those regions.

    Parameters
    ----------
    data : array-like, shape (N,)
        The y-values of the measured data, with N data points.
    x_data : array-like, shape (N,), optional
        The x-values of the measured data. Default is None, which will create an
        array from -1 to 1 with N points.
    method : str, optional
        A string indicating the algorithm to use for fitting the baseline; can be any
        non-optimizer algorithm in pybaselines. Default is 'asls'.
    regions : array-like, shape (M, 2), optional
        The two dimensional array containing the start and stop indices for each region of
        interest. Each region is defined as ``data[start:stop]``. Default is ((None, None),),
        which will use all points.
    sampling : int or array-like, optional
        The sampling step size for each region defined in `regions`. If `sampling` is an
        integer, then all regions will use the same index step size; if `sampling` is an
        array-like, its length must be equal to `M`, the first dimension in `regions`.
        Default is 1, which will use all points.
    lam : float or None, optional
        The value for smoothing the calculated interpolated baseline using Whittaker
        smoothing, in order to reduce the kinks between regions. Default is None, which
        will not smooth the baseline; a value of 0 will also not perform smoothing.
    diff_order : int, optional
        The difference order used for Whittaker smoothing of the calculated baseline.
        Default is 2.
    method_kwargs : dict, optional
        A dictionary of keyword arguments to pass to the selected `method` function.
        Default is None, which will use an empty dictionary.

    Returns
    -------
    baseline : numpy.ndarray, shape (N,)
        The baseline calculated with the optimum parameter.
    params : dict
        A dictionary with the following items:

        * 'x_fit': numpy.ndarray, shape (P,)
            The truncated x-values used for fitting the baseline.
        * 'y_fit': numpy.ndarray, shape (P,)
            The truncated y-values used for fitting the baseline.
        * 'baseline_fit': numpy.ndarray, shape (P,)
            The truncated baseline before interpolating from `P` points to `N` points.
        * 'method_params': dict
            A dictionary containing the output parameters for the fit using the selected
            method.

    Raises
    ------
    ValueError
        Raised if `regions` is not two dimensional, if `sampling` is not the same length
        as `rois.shape[0]`, if any values in `sampling` or `regions` is less than 1, if
        segments in `regions` overlap, or if any value in `regions` is greater than the
        length of the input data.

    Notes
    -----
    Uses Whittaker smoothing to smooth the transitions between regions rather than LOESS
    as used in [4]_.

    Uses binning rather than direct truncation of the regions in order to get better
    results for noisy data.

    References
    ----------
    .. [4] Liland, K., et al. Customized baseline correction. Chemometrics and
            Intelligent Laboratory Systems, 2011, 109(1), 51-56.

    """


@_optimizers_wrapper
def optimize_pls(data, method='arpls', opt_method='V-Curve', min_value=4, max_value=7, step=0.5,
                 method_kwargs=None, euclidean=False, gcv_scale=1., n_samples=0, x_data=None):
    """
    Optimizes the regularization parameter for penalized least squares methods.

    Parameters
    ----------
    data : array-like, shape (N,)
        The y-values of the measured data, with N data points.
    method : str, optional
        A string indicating the Whittaker-smoothing or spline method
        to use for fitting the baseline. Default is 'arpls'.
    opt_method : {'V-Curve', 'L-Curve', 'U-Curve', 'GCV'}, optional
        The optimization method used to optimize `lam`. Supported methods are:

        * 'V-Curve'
        * 'L-Curve'
        * 'U-Curve'
        * 'GCV'

        Details on each optimization method are in the Notes section below.
    min_value : int or float, optional
        The minimum value for the `lam` value to use with the indicated method. Should
        be the exponent to raise to the power of 10 (eg. a `min_value` value of 2
        designates a `lam` value of 10**2). Default is 4.
    max_value : int or float, optional
        The maximum value for the `lam` value to use with the indicated method. Should
        be the exponent to raise to the power of 10 (eg. a `max_value` value of 3
        designates a `lam` value of 10**3). Default is 7.
    step : int or float, optional
        The step size for iterating the parameter value from `min_value` to `max_value`.
        Should be the exponent to raise to the power of 10 (eg. a `step` value of 1
        designates a `lam` value of 10**1). Default is 0.5.
    method_kwargs : dict, optional
        A dictionary of keyword arguments to pass to the selected `method` function.
        Default is None, which will use an empty dictionary.
    euclidean : bool, optional
        Only used if `opt_method` is 'U-curve'. If False (default), the optimization metric
        is the minimum of the sum of the normalized fidelity and penalty values [1]_, which is
        equivalent to the minimum graph distance from the origin. If True, the metric is the
        euclidean distance from the origin, similar to [2]_ and [3]_.
    rho : float, optional
        Only used if `opt_method` is 'GCV'. The stabilization parameter for the modified
        generalized cross validation (mGCV) criteria. A value of 1 defines normal GCV, while
        higher values of `rho` stabilize the scores to make a single, global minima value
        more likely (when applied to smoothing). If None (default), the value of `rho` will
        be selected following [4]_, with the value being 1.3 if ``len(data)`` is less than
        100, otherwise 2.
    n_samples : int, optional
        Only used if `opt_method` is 'GCV'. If 0 (default), will calculate the
        analytical trace. Otherwise, will use stochastic trace estimation with a matrix of
        (N, `n_samples`) Rademacher random variables (ie. either -1 or 1).
    x_data : array-like, shape (N,), optional
        The x-values of the measured data. Default is None, which will create an
        array from -1 to 1 with N points.

    Returns
    -------
    baseline : numpy.ndarray, shape (N,)
        The baseline calculated with the optimum parameter.
    params : dict
        A dictionary with the following items:

        * 'optimal_parameter': float
            The `lam` value that minimized the computed metric.
        * 'metric': numpy.ndarray, shape (P,)
            The computed metric for each `lam` value tested.
        * 'method_params': dict
            A dictionary containing the output parameters for the optimal fit.
            Items will depend on the selected `method`.
        * 'fidelity': numpy.ndarray, shape (P,)
            Only returned if `opt_method` is 'U-curve'. The computed non-normalized
            fidelity term for each `lam` value tested. For
            most algorithms within pybaselines, this is equivalent to the weighted residual
            sum of squares (eg. ``sum(weights * (data - baseline)**2)``)
        * 'penalty': numpy.ndarray, shape (P,)
            Only returned if `opt_method` is 'U-curve'. The computed non-normalized penalty
            values for each `lam` value tested.
        * 'wrss': numpy.ndarray, shape (P,)
            Only returned if `opt_method` is 'GCV'. The weighted residual sum of
            squares (eg. ``sum(weights * (data - baseline)**2)``) for each `lam` value tested.
        * 'edf': numpy.ndarray, shape (P,)
            Only returned if `opt_method` is 'GCV'. The computed trace of the smoother
            matrix for each `lam` value tested, which signifies the effective dimension
            for the system.

    Raises
    ------
    ValueError
        Raised if `opt_method` is 'GCV' and the input `rho` is less than 1.
    NotImplementedError
        Raised if `method` is 'beads' and `opt_method` is 'GCV'.

    See Also
    --------
    pybaselines.optimizers.optimize_extended_range

    Notes
    -----
    `opt_method` 'U-Curve' requires that the sum of the normalized penalty and fidelity values
    is roughly 'U' shaped (see Figure 5 in [1]_), which depends on appropriate selection of
    `min_value` and `max_value` such that penalty continually decreases and fidelity
    continually increases as `lam` increases.

    For `opt_method` 'U-Curve', the multipliers on `lam` used in methods `drpls` or `aspls`,
    ``(1 - eta * weights)`` and ``alpha``, respectively, are omitted from the penalty term.
    Otherwise, the penalty term shows little change with varying `lam` and gives bad results.
    Likewise, for method='iasls', the penalty term from `lam_1` is omitted since its gradient
    with respect to `lam` is assumed to be 0. More advanced optimization varying both `lam`
    and `lam_1` is possible, but not supported within this method.

    Uses a grid search for optimization since the objective functions for all supported
    `opt_method` inputs are highly non-smooth (ie. many local minima) when performing
    baseline correction, due to the reliance of calculated weights on the input `lam`.
    Scalar minimization using :func:`scipy.optimize.minimize_scalar` was found to
    perform okay in most cases, but it would also not allow some methods like 'U-Curve'
    which requires calculating with all `lam` values before computing the objective.

    The range of values to test is generated using
    ``numpy.arange(min_value, max_value, step)``, so `max_value` is likely not included in
    the range of tested values.

    References
    ----------
    .. [1] Park, A., et al. Automatic Selection of Optimal Parameter for Baseline Correction
            using Asymmetrically Reweighted Penalized Least Squares. Journal of the Institute
            of Electronics and Information Engineers, 2016, 53(3), 124-131.
    .. [2] Belge, M., et al. Efficient determination of multiple regularization parameters in
            a generalized L-curve framework. Inverse Problems, 2002, 18, 1161-1183.
    .. [3] Andriyana, Y., et al. P-splines quantile regression estimation in varying
            coefficient models. TEST, 2014, 23, 153-194.
    .. [4] Lukas, M., et al. Practical use of robust GCV and modified GCV for spline
            smoothing. Computational Statistics, 2016, 31, 269-289.

    """
