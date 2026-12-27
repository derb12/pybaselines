=======================
Miscellaneous Baselines
=======================

Introduction
------------

Miscellaneous algorithms are those that do not fit in existing categories
within pybaselines.

Algorithms
----------

interp_pts (Interpolation between points)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:meth:`~.Baseline.interp_pts` interpolates between input points using line segments
or splines of different orders. The function is mainly intended for usage
with user interfaces and is not encouraged otherwise.

.. note::
   Unlike most other algorithms in pybaselines, `interp_pts` only requires inputting
   the x-values of the data rather than the y-values.


.. plot::
   :align: center
   :include-source: False
   :show-source-link: True

    import warnings

    import numpy as np
    import matplotlib.pyplot as plt
    from pybaselines.utils import gaussian
    from pybaselines import Baseline

    warnings.filterwarnings('ignore', message='"interp_pts" is deprecated')

    x = np.linspace(1, 1000, 500)
    signal = (
        gaussian(x, 6, 180, 5)
        + gaussian(x, 8, 350, 10)
        + gaussian(x, 15, 400, 8)
        + gaussian(x, 13, 700, 12)
        + gaussian(x, 9, 800, 10)
    )
    baseline = 5 + 15 * np.exp(-x / 400)
    noise = np.random.default_rng(1).normal(0, 0.2, x.size)
    y = signal + baseline + noise

    # (x, y) pairs representing each point
    points = (
        (0, 20), (140, 15.5), (250, 12.8),
        (540, 8.75), (750, 7.23), (1001, 6.25)
    )

    baseline_fitter = Baseline(x, check_finite=False)
    linear_baseline = baseline_fitter.interp_pts(x, points)[0]
    spline_baseline = baseline_fitter.interp_pts(x, points, interp_method='cubic')[0]

    fig, ax = plt.subplots(tight_layout={'pad': 0.2})
    data_handle = ax.plot(x, y)
    baseline_handle = ax.plot(x, linear_baseline, '--')
    baseline_handle_2 = ax.plot(x, spline_baseline, ':')
    points_handle = ax.plot(*list(zip(*points)), 'ro')
    ax.set_yticks([])
    ax.set_xticks([])
    ax.legend(
        (data_handle[0], baseline_handle[0], baseline_handle_2[0], points_handle[0]),
        ('data', 'linear interpolation', 'cubic spline interpolation', 'anchor points'),
        frameon=False
    )
    plt.show()


There is no figure showing the fits for various baseline types for this method
since it solely depends on the user-defined anchor points.

beads (Baseline Estimation And Denoising with Sparsity)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:meth:`~.Baseline.beads` decomposes the input data into baseline and pure, noise-free signal by
modeling the baseline as a low pass filter and by considering the signal and its derivatives
as sparse. The minimized equation for calculating the pure signal is given as:

.. math::

    \frac{1}{2} ||H(y - s)||_2^2
    + \lambda_0 \sum\limits_{i}^{N} \theta(s_i, r)
    + \lambda_1 \sum\limits_{i}^{N - 1} \phi(\Delta^1 s_i)
    + \lambda_2 \sum\limits_{i}^{N - 2} \phi(\Delta^2 s_i)

where :math:`y` is the measured data, :math:`s` is the calculated pure signal,
:math:`H` is a high pass filter, :math:`\theta()` is a differentiable, symmetric
or asymmetric penalty function on the calculated signal, :math:`r` is the asymmetry
of :math:`\theta()` by which negative values are penalized more, :math:`\Delta^1` and :math:`\Delta^2`
are :ref:`finite-difference operators <difference-matrix-explanation>` of order 1
and 2, respectively, and :math:`\phi()` is a differentiable, symmetric penalty function
approximating the L1 loss (mean absolute error) applied to the first and second derivatives
of the calculated signal.

The calculated baseline, :math:`v`, upon convergence of calculating the pure signal is given by:

.. math::

    v = y - s - H(y - s)

.. plot::
   :align: center
   :context: reset
   :include-source: False
   :show-source-link: True

    import matplotlib.pyplot as plt
    import numpy as np
    from pybaselines import Baseline, utils


    fit_params = [
        (500, 6, 0.01),
        (0.01, 8, 0.08),
        (80, 8, 0.01),
        (0.2, 6, 0.04),
        (100, 1, 0.01)
    ]
    x, data, axes = utils._create_documentation_plots_1d()
    baseline_fitter = Baseline(x)
    for i, (ax, y) in enumerate(zip(axes, data)):
        alpha, asymmetry, freq_cutoff = fit_params[i]
        baseline, params = baseline_fitter.beads(
            y, freq_cutoff=freq_cutoff, alpha=alpha, asymmetry=asymmetry, tol=1e-3,
            lam_0=None, lam_1=None, lam_2=None
        )
        ax.plot(baseline, 'g--')

The signal with both noise and baseline removed can also be obtained from the output
of the beads method by accessing the 'signal' key in the output parameters.

.. plot::
   :align: center
   :context: close-figs
   :include-source: False
   :show-source-link: True

    x, data, axes = utils._create_documentation_plots_1d()
    baseline_fitter = Baseline(x)
    for i, (ax, y) in enumerate(zip(axes, data)):
        alpha, asymmetry, freq_cutoff = fit_params[i]
        baseline, params = baseline_fitter.beads(
            y, freq_cutoff=freq_cutoff, alpha=alpha, asymmetry=asymmetry, tol=1e-3,
            lam_0=None, lam_1=None, lam_2=None
        )

        ax.clear()  # remove the old plots in the axis
        data_handle = ax.plot(y)
        signal_handle = ax.plot(params['signal'])

    axes[-1].clear()  # remove the old legend
    axes[-1].legend(
        (data_handle[0], signal_handle[0]),
        ('data', 'signal from beads'), loc='center', frameon=False
    )

pybaselines version 1.3.0 introduced an optional simplification of the :math:`\lambda_0`,
:math:`\lambda_1`, :math:`\lambda_2` regularization parameter selection using the procedure
recommended by the BEADS manuscript through the addition of the parameter :math:`\alpha`.
In detail, it is assumed that each :math:`\lambda_d` value is approximately proportional to some
constant :math:`\alpha` divided by the L1 norm of the d'th derivative of the input data
such that:

.. math::
    :label: lam_eq

    \lambda_0 = \frac{\alpha}{||y||_1},
    \lambda_1 = \frac{\alpha}{||y'||_1},
    \lambda_2 = \frac{\alpha}{||y''||_1}

Such a parametrization allows varying just :math:`\alpha`, which simplifies basic usage and
allows for easier integration within optimization frameworks to find the best regularization
parameter, as demonstrated by `Bosten, et al. <https://doi.org/10.1016/j.chroma.2023.464360>`_,
and made available through :meth:`~.Baseline.optimize_pls`.

At first glance, Eq. :eq:`lam_eq` seems to have an issue in that the penalties within the BEADS
algorithm are applied to the calculated signal, while the estimated :math:`\lambda_d` values
will be based on the input data, which is composed of the signal, baseline, and noise.
Due to this, the estimate for :math:`\lambda_0` is affected by an overestimation of the
signal's L1 norm, while also not accounting for the asymmetry of the penalty function
:math:`\theta()`. Further, while the estimates for :math:`\lambda_1` and :math:`\lambda_2`
are less affected by the baseline since taking the derivatives eliminates some
contributions from the baseline, the influence of noise is amplified, as demonstrated
in the figure below, also resulting in an overestimation of their L1 norms. In practice,
however, this systematic norm overestimation can be accounted for by simply selecting a larger
:math:`\alpha`, and Eq. :eq:`lam_eq` ends up being a fairly good first approximation to
allow one value to determine all three regularization terms.

.. plot::
   :align: center
   :context: close-figs
   :include-source: False
   :show-source-link: True

    x, y_no_noise, known_baseline = utils.make_data(
        return_baseline=True, noise_std=0.001, bkg_type='sine'
    )
    true_y = y_no_noise - known_baseline
    x, y = utils.make_data(noise_std=0.1, bkg_type='sine')
    # subtract the minimum so it plots nicer with the pure signal
    y -= y.min()

    _, (ax1, ax2, ax3) = plt.subplots(nrows=3, sharex=True)
    dy = np.gradient(y)
    d2y = np.gradient(dy)
    true_dy = np.gradient(true_y)
    true_d2y = np.gradient(true_dy)
    ax1.plot(x, y, label='data')
    ax1.plot(x, true_y, '--', label='true signal')
    ax2.plot(x, dy)
    ax2.plot(x, true_dy, '--')
    ax3.plot(x, d2y, label='data')
    ax3.plot(x, true_d2y, '--', label='true signal')

    ax1.legend()
    ax1.set_ylabel('0th Derivative')
    ax2.set_ylabel('1st Derivative')
    ax3.set_ylabel('2nd Derivative')

    plt.figure()
    deriv_values = np.arange(3, dtype=int)
    plt.plot(
        deriv_values,
        [abs(y).sum(), abs(dy).sum(), abs(d2y).sum()],
        'o-', label='data'
    )
    plt.plot(
        deriv_values,
        [abs(true_y).sum(), abs(true_dy).sum(), abs(true_d2y).sum()],
        'o--', label='true signal'
    )

    plt.xlabel('Derivative Order')
    plt.xticks(deriv_values)
    plt.ylabel('L1 Norm')
    plt.semilogy()
    plt.legend()
