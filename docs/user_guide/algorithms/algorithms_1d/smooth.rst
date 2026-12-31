===================
Smoothing Baselines
===================

Introduction
------------

Smoothing algorithms use moving-window based smoothing operations such as moving averages,
moving medians, and Savitzky-Golay filtering to eliminate peaks and leave only the baseline.

Most smoothing-based methods will perform the smoothing, then use
:ref:`thresholding <thresholding-explanation>` to define the next iteration's data for smoothing
as the minimum of the smoothed data and the current data. A basic demonstration of the resulting
peak-smoothing effect is shown below using a moving average as the smoothing operation, with the
top figure showing thresholding for a single iteration and the bottom figure showing subsequent
iterations with the peak region eventually being filtered out.

.. plot::
   :align: center
   :context: reset
   :include-source: False
   :show-source-link: True

    import numpy as np
    import matplotlib.pyplot as plt
    from scipy.ndimage import uniform_filter1d
    from pybaselines.utils import gaussian

    x = np.linspace(1, 1000, 500)
    noise = np.random.default_rng(1).normal(0, 0.2, x.size)
    y = gaussian(x, 15, 500, 8) + noise

    fig, (ax, ax2) = plt.subplots(nrows=2, tight_layout={'pad': 0.2})
    ax.plot(y, label='data')
    ax2.plot(y, label='data')
    for i in range(16):
        fit = uniform_filter1d(y, 21)
        y = np.minimum(y, fit)
        if i % 5 == 0:
            ax2.plot(y, label=f'iteration {i + 1}')
        if i == 0:
            ax.plot(fit, label='smoothed')
            ax.plot(y, label='min(data, smoothed)')

    for axis in (ax, ax2):
        axis.set_yticks([])
        axis.set_xticks([])
        axis.legend()

    plt.show()


.. note::
   The window size used for smoothing-based algorithms is index-based, rather
   than based on the units of the data, so proper conversions must be done
   by the user to get the desired window size.


Algorithms
----------

noise_median (Noise Median method)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:meth:`~.Baseline.noise_median` estimates the baseline as the median value within
a moving window. The resulting baseline is then smoothed by convolving with a Gaussian
kernel. Note that this method does not perform well for tightly-grouped peaks.

.. plot::
   :align: center
   :context: reset
   :include-source: False
   :show-source-link: True

    import numpy as np
    from pybaselines import Baseline, utils


    x, data, axes = utils._create_documentation_plots_1d()
    baseline_fitter = Baseline(x)
    for i, (ax, y) in enumerate(zip(axes, data)):
        if i == 1:
            half_window = 100
            smooth_half_window = 50
        else:
            half_window = 60
            smooth_half_window = 20
        baseline, params = baseline_fitter.noise_median(
            y, half_window, smooth_half_window=smooth_half_window,
            pad_kwargs={'extrapolate_window': 20}
        )
        ax.plot(baseline, 'g--')


snip (Statistics-sensitive Non-linear Iterative Peak-clipping)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:meth:`~.Baseline.snip` iteratively takes the element-wise minimum of each value
and the average of the values at the left and right edge of a window centered
at the value. The size of the half-window is incrementally increased from 1 to the
specified maximum size, which should be set to approximately half of the
index-based width of the largest peak or feature.

.. plot::
   :align: center
   :context: close-figs
   :include-source: False
   :show-source-link: True

    x, data, axes = utils._create_documentation_plots_1d()
    baseline_fitter = Baseline(x)
    for i, (ax, y) in enumerate(zip(axes, data)):
        if i == 1:
            half_window = 28
        else:
            half_window = 17
        baseline, params = baseline_fitter.snip(
            y, half_window, pad_kwargs={'extrapolate_window': 20}
        )
        ax.plot(baseline, 'g--')


A smoother baseline can be obtained from the snip function by setting ``decreasing``
to True, which reverses the half-window size range to start at the maximum size and end at 1.
Further, smoothing can optionally be performed to make the baseline better fit noisy
data. The baselines when using decreasing window size and smoothing is shown below.

.. plot::
   :align: center
   :context: close-figs
   :include-source: False
   :show-source-link: True

    x, data, axes = utils._create_documentation_plots_1d()
    baseline_fitter = Baseline(x)
    for i, (ax, y) in enumerate(zip(axes, data)):
        if i == 1:
            half_window = 29
        else:
            half_window = 17
        baseline, params = baseline_fitter.snip(
            y, half_window, decreasing=True, smooth_half_window=3,
            pad_kwargs={'extrapolate_window': 20}
        )
        ax.plot(baseline, 'g--')


swima (Small-Window Moving Average)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:meth:`~.Baseline.swima` iteratively takes the element-wise minimum of either the
data (first iteration) or the previous iteration's baseline and the data/previous baseline
smoothed with a moving average. The window used for the moving average smoothing is
incrementally increased to smooth peaks until convergence is reached.

.. plot::
   :align: center
   :context: close-figs
   :include-source: False
   :show-source-link: True

    x, data, axes = utils._create_documentation_plots_1d()
    baseline_fitter = Baseline(x)
    for i, (ax, y) in enumerate(zip(axes, data)):
        if i == 0:
            smooth_half_window = 11
        else:
            smooth_half_window = 5
        baseline, params = baseline_fitter.swima(y, smooth_half_window=smooth_half_window,
        pad_kwargs={'extrapolate_window': 20}
        )
        ax.plot(baseline, 'g--')


ipsa (Iterative Polynomial Smoothing Algorithm)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:meth:`~.Baseline.ipsa` iteratively smooths the input data using a second-order
Savitzky-Golay filter until the exit criteria is reached.

.. plot::
   :align: center
   :context: close-figs
   :include-source: False
   :show-source-link: True

    x, data, axes = utils._create_documentation_plots_1d()
    baseline_fitter = Baseline(x)
    for i, (ax, y) in enumerate(zip(axes, data)):
        if i == 1:
            half_window = 150
        else:
            half_window = 50
        baseline, params = baseline_fitter.ipsa(
            y, half_window, pad_kwargs={'extrapolate_window': 20}
        )
        ax.plot(baseline, 'g--')


ria (Range Independent Algorithm)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:meth:`~.Baseline.ria` first extrapolates a linear baseline from the left and/or
right edges of the data and adds Gaussian peaks to these baselines, similar to the
:ref:`optimize_extended_range <extending-data-explanation>` function, and
records their initial areas. The data is then iteratively smoothed using a
zero-order Savitzky-Golay filter (moving average) until the area of the extended
regions after subtracting the smoothed data from the initial data is close to
their starting areas.

.. plot::
   :align: center
   :context: close-figs
   :include-source: False
   :show-source-link: True

    x, data, axes = utils._create_documentation_plots_1d()
    baseline_fitter = Baseline(x)
    for i, (ax, y) in enumerate(zip(axes, data)):
        if i == 1:
            width_scale = 0.3
            half_window = 40
        else:
            width_scale = 0.12
            half_window = 30
        baseline, params = baseline_fitter.ria(
            y, half_window=half_window, width_scale=width_scale,
            pad_kwargs={'extrapolate_window': 20}
        )
        ax.plot(baseline, 'g--')


peak_filling (4S Peak Filling Algorithm)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:meth:`~.Baseline.peak_filling` performs four "S" steps: smooth, subsample, suppress,
and stretch. In detail, the method smooths and truncates the input. Each value is then
replaced in-place by the minimum of the value or the average of the moving window, with
the half-window size decreasing exponentially from the input `half_window` to 1. The result
is then interpolated back into the original data size.

.. plot::
   :align: center
   :context: close-figs
   :include-source: False
   :show-source-link: True

    x, data, axes = utils._create_documentation_plots_1d()
    baseline_fitter = Baseline(x)
    for i, (ax, y) in enumerate(zip(axes, data)):
        if i == 1:
            max_iter = 5
            half_window = 6
        elif i == 3:
            max_iter = 3
            half_window = 3
        else:
            max_iter = 3
            half_window = 10
        baseline, params = baseline_fitter.peak_filling(
            y, half_window=half_window, max_iter=max_iter, lam_smooth=1e0
        )
        ax.plot(baseline, 'g--')
