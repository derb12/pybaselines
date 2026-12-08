# -*- coding: utf-8 -*-
"""Helper functions for working with penalized linear systems.

Created on April 30, 2023
@author: Donald Erb

"""

import warnings

import numpy as np
from scipy.linalg import (
    cholesky, cho_solve, eig_banded, eigh_tridiagonal, lu_factor, lu_solve, solve
)
from scipy.sparse import issparse, kron
from scipy.sparse.linalg import splu, spsolve

from .._banded_utils import diff_penalty_diagonals, diff_penalty_matrix, difference_matrix
from .._compat import identity
from .._validation import _check_lam, _check_scalar, _check_scalar_variable
from ..utils import ParameterWarning


def _face_splitting(basis):
    """
    Performs the face-splitting product on the input two dimensional basis matrix.

    Parameters
    ----------
    basis : numpy.ndarray or scipy.sparse.spmatrix or scipy.sparse.sparray
        The two dimensional dense or sparse matrix, with shape (`M`, `N`).

    Returns
    -------
    output : numpy.ndarray or scipy.sparse.spmatrix or scipy.sparse.sparray
        The face-splitting product of the input basis matrix with itself, with
        shape (`M`, `N**2`). Is the same sparse or dense type as the input.

    References
    ----------
    Eilers, P., et al. Fast and compact smoothing on large multidimensional grids. Computational
    Statistics and Data Analysis, 2006, 50(1), 61-76.

    https://wikipedia.org/wiki/Khatri%E2%80%93Rao_product#Face-splitting_product

    """
    ones = np.ones((1, basis.shape[1]))
    # NOTE cannot just use np.multiply to generalize until scipy sparse matrices are no
    # longer supported since they overload __mul__ for matrix multiplication
    if issparse(basis):
        output = kron(basis, ones).multiply(kron(ones, basis))
    else:
        output = np.kron(basis, ones) * (np.kron(ones, basis))
    return output


def diff_penalty_matrix_2d(data_size, lam=1., diff_order=2, diff_format='csr', mask=None):
    """
    Creates the 2D finite difference penalty matrix.

    Parameters
    ----------
    data_size : tuple[int, int]
        The number of data points for the system along the rows and columns, respectively.
    lam : float or tuple[float, float], optional
        The penalty factor applied to the difference matrix for the rows and columns,
        respectively. If a single value is given, both will use the same value. Larger
        values produce smoother results. Must be greater than 0. Default is 1.
    diff_order : int or tuple[int, int], optional
        The difference order of the penalty for the rows and columns, respectively. If
        a single value is given, both will use the same value.
        Default is 2 (second order difference).
    diff_format : str or None, optional
        The sparse format to use for the penalty matrix. Default is 'csr'.
    mask : array-like, shape (M, N), optional
        A Boolean array, in which all indices that are `True` denote indices that should
        be ignored. If None (default), denotes all values should be included.

    Returns
    -------
    scipy.sparse.spmatrix or scipy.sparse.sparray
        The penalty matrix. The final shape is
        (``numpy.prod(data_size)``, ``numpy.prod(data_size)``).

    """
    diff_order = _check_scalar_variable(
        diff_order, allow_zero=False, variable_name='difference order', two_d=True, dtype=int
    )
    rows, cols = data_size
    lams = _check_lam(lam, two_d=True)
    if mask is None:
        penalty_rows = kron(diff_penalty_matrix(rows, diff_order[0]), identity(cols))
        penalty_cols = kron(identity(rows), diff_penalty_matrix(cols, diff_order[1]))
    else:
        fit_mask_r = np.logical_not(mask)
        fit_mask_c = fit_mask_r.copy()
        for _ in range(diff_order[0]):
            fit_mask_r = fit_mask_r[1:, :] & fit_mask_r[:-1, :]
        for _ in range(diff_order[1]):
            fit_mask_c = fit_mask_c[:, 1:] & fit_mask_c[:, :-1]

        # TODO might be nice to generalize this part once array-like lam values are allowed,
        # since it uses the same calc
        D_rows = kron(
            difference_matrix(rows, diff_order[0], 'csc', making_penalty=True), identity(cols)
        )
        D_cols = kron(
            identity(rows), difference_matrix(cols, diff_order[1], 'csc', making_penalty=True)
        )
        penalty_rows = D_rows.T @ D_rows.multiply(fit_mask_r.ravel()[:, None])
        penalty_cols = D_cols.T @ D_cols.multiply(fit_mask_c.ravel()[:, None])

    return (lams[0] * penalty_rows + lams[1] * penalty_cols).asformat(diff_format, copy=False)


class PenalizedSystem2D:
    """
    An object for setting up and solving penalized least squares linear systems.

    Attributes
    ----------
    diff_order : numpy.ndarray[int, int]
        The difference order of the penalty.
    main_diagonal : numpy.ndarray
        The values along the main diagonal of the penalty matrix.
    penalty : scipy.sparse.spmatrix or scipy.sparse.sparray
        The current penalty. Originally is `original_diagonals` after multiplying by `lam`
        and applying padding, but can also be changed by calling
        :meth:`~PenalizedSystem2D.add_penalty`. Reset by calling
        :meth:`~PenalizedSystem2D.reset_diagonals`.
    symmetric : bool
        Whether the linear system is symmetric.

    Notes
    -----
    If the penalty is symmetric, the sparse system could be solved much faster using
    CHOLMOD from SuiteSparse (https://github.com/DrTimothyAldenDavis/SuiteSparse) through
    the python bindings provided by scikit-sparse (https://github.com/scikit-sparse/scikit-sparse),
    but it is not worth implementing here since this code will rarely be used.

    References
    ----------
    Eilers, P., et al. Fast and compact smoothing on large multidimensional grids. Computational
    Statistics and Data Analysis, 2006, 50(1), 61-76.

    """

    def __init__(self, data_size, lam=1, diff_order=2, symmetric=True):
        """
        Initializes the banded system.

        Parameters
        ----------
        data_size : Sequence[int, int]
            The number of data points for the system.
        lam : float or Sequence[float, float], optional
            The penalty factor applied to the difference matrix for the rows and columns,
            respectively. If a single value is given, both will use the same value. Larger
            values produce smoother results. Must be greater than 0. Default is 1.
        diff_order : int or Sequence[int, int], optional
            The difference order of the penalty for the rows and columns, respectively. If
            a single value is given, both will use the same value.
            Default is 2 (second order difference).
        symmetric : bool, optional
            Whether the linear system is symmetric. Default is True.

        """
        self._num_bases = data_size
        self.reset_diagonals(lam, diff_order, symmetric)

    @property
    def tot_bases(self):
        """
        The total number of basis functions for the system.

        Returns
        -------
        int
            The total number of basis functions for the system.

        """
        return np.prod(self._num_bases)

    @property
    def shape(self):
        """
        The shape of the data being fit by the penalized system.

        Returns
        -------
        tuple[int, int]
            The shape of the data that the system corresponds to.

        """
        return self._num_bases

    def add_penalty(self, penalty):
        """
        Updates `self.penalty` with an additional penalty and updates the bands.

        Parameters
        ----------
        penalty : array-like
            The additional penalty to add to `self.penalty`.

        Returns
        -------
        numpy.ndarray
            The updated `self.penalty`.

        """
        self.penalty = self.penalty + penalty
        self._update_bands()

        return self.penalty

    def _update_bands(self):
        """
        Updates the number of bands and the index of the main diagonal in `self.penalty`.

        Only relevant if setup as a banded matrix.

        """
        self.main_diagonal = self.penalty.diagonal()

    def reset_diagonals(self, lam=1, diff_order=2, symmetric=True):
        """
        Resets the diagonals of the system and all of the attributes.

        Useful for reusing the penalized system for a different `lam` value.

        Parameters
        ----------
        lam : float or Sequence[int, int], optional
            The penalty factor applied to the difference matrix for the rows and columns,
            respectively. If a single value is given, both will use the same value. Larger
            values produce smoother results. Must be greater than 0. Default is 1.
        diff_order : int or Sequence[int, int], optional
            The difference order of the penalty for the rows and columns, respectively. If
            a single value is given, both will use the same value.
            Default is 2 (second order difference).
        symmetric : bool, optional
            Whether the linear system is symmetric. Default is True.

        """
        self.diff_order = _check_scalar_variable(
            diff_order, allow_zero=False, variable_name='difference order', two_d=True, dtype=int
        )
        self.lam = _check_lam(lam, two_d=True)
        self.symmetric = symmetric

        self.penalty = diff_penalty_matrix_2d(
            self._num_bases, self.lam, self.diff_order, diff_format='csc'
        )

        self._update_bands()

    def solve(self, y, weights, penalty=None, rhs_extra=None):
        """
        Solves the penalized linear equation.

        Solves ``(P + W) @ x = w * y``, where `P` is the penalty, `w` are the weights,
        and `W` is a diagonal matrix with `w` on the diagonal.

        Parameters
        ----------
        y : numpy.ndarray
            The y-values for fitting the spline.
        weights : numpy.ndarray
            The weights for each y-value. Will also be added to the diagonal of the
            penalty.
        penalty : scipy.sparse.spmatrix or scipy.sparse.sparray
            The penalty to use for solving. Default is None which uses the object's
            penalty.
        rhs_extra : float or numpy.ndarray, optional
            If supplied, `rhs_extra` will be added to the right hand side
            of the equation before solving. Default is None, which adds nothing.

        Returns
        -------
        numpy.ndarray, shape (N,)
            The solution to the linear system, `x`.

        """
        if penalty is None:
            lhs = self.add_diagonal(weights)
        else:
            penalty.setdiag(penalty.diagonal() + weights)
            lhs = penalty
        rhs = weights * y
        if rhs_extra is not None:
            rhs = rhs + rhs_extra

        return self.direct_solve(lhs, rhs)

    def direct_solve(self, lhs, rhs, overwrite_ab=False, overwrite_b=False, check_finite=False):
        """
        Solves the linear system ``lhs @ x = rhs``.

        Parameters
        ----------
        lhs : scipy.sparse.spmatrix or scipy.sparse.sparray
            The left hand side of the equation.
        rhs : numpy.ndarray or scipy.sparse.spmatrix or scipy.sparse.sparray
            The right hand side of the equation.
        overwrite_ab : bool, optional
            Whether to overwrite `lhs` when using any of the solvers. Default is False.
            Written as 'overwrite_ab' rather than 'overwrite_a' for compatible usage
            with pybaselines._banded_utils.PenalizedSystem.
        overwrite_b : bool, optional
            Whether to overwrite `rhs` when using any of the solvers. Default is False.
        check_finite : bool, optional
            Whether to check if the inputs are finite. Default is False.

        Returns
        -------
        output : numpy.ndarray, shape (N,) or (M, N)
            The solution to the linear system, with the same shape as `rhs`.

        """
        if issparse(lhs):
            if self.symmetric:
                output = self.factorized_solve(self.factorize(lhs), rhs)
            else:
                # faster to directly use spsolve instead of factorizing then solving for
                # non-symmetric
                output = spsolve(lhs, rhs)
        else:
            assume_a = 'pos' if self.symmetric else 'gen'
            # set lower=True since it's consistently used elsewhere
            output = solve(
                lhs, rhs, lower=True, assume_a=assume_a, overwrite_a=overwrite_ab,
                overwrite_b=overwrite_b, check_finite=check_finite
            )
        return output

    def add_diagonal(self, value):
        """
        Adds a diagonal array to the original penalty matrix.

        Parameters
        ----------
        value : float or numpy.ndarray
            The diagonal array to add to the penalty matrix.

        Returns
        -------
        scipy.sparse.spmatrix or scipy.sparse.sparray
            The penalty matrix with the main diagonal updated.

        """
        self.penalty.setdiag(self.main_diagonal + value)
        return self.penalty

    def reset_diagonal(self):
        """Sets the main diagonal of the penalty matrix back to its original value."""
        self.penalty.setdiag(self.main_diagonal)

    def factorize(self, lhs, overwrite_ab=False, check_finite=False):
        """
        Calculates the factorization of ``A`` for the linear equation ``A x = b``.

        Parameters
        ----------
        lhs : array-like, shape (M, N)
            The left-hand side of the equation, in banded format. `lhs` is assumed to be
            some slight modification of `self.penalty` in the same format (reversed, lower,
            number of bands, etc. are all the same).
        overwrite_ab : bool, optional
            Whether to overwrite `lhs` during factorization. Default is False.
            Written as 'overwrite_ab' rather than 'overwrite_a' for compatible usage
            with pybaselines._banded_utils.PenalizedSystem.
        check_finite : bool, optional
            Whether to check if the inputs are finite. Default is False.

        Returns
        -------
        factorization : Callable or tuple[np.ndarray, bool] or tuple[np.ndarray, np.ndarray]
            The factorization of `lhs`.

        References
        ----------
        https://portal.nersc.gov/project/sparse/superlu/superlu_ug.pdf

        """
        if issparse(lhs):
            # SuperLU's symmetric mode technically only denotes that the sparsity pattern is
            # symmetric, not the actual matrix, so could be relevant even for aspls and drpls;
            # however, aspls and drpls with eta ~ 1 can be highly affected by the diagonal
            # pivot threshold -> factorize much slower with diag_pivot_thresh >~ 0.1 or have
            # significantly higher error with diag_pivot_thresh ~< 0.001, so better to just use
            # default permutation for non-symmetric matrices
            if self.symmetric:
                # options from https://portal.nersc.gov/project/sparse/superlu/faq.html#sym-problem
                splu_options = {
                    'diag_pivot_thresh': 0.01, 'permc_spec': 'MMD_AT_PLUS_A',
                    'options': {'SymmetricMode': True}
                }
            else:
                splu_options = {}
            factorization = splu(lhs.tocsc(), **splu_options).solve
        else:
            if self.symmetric:
                # note: cholesky is a little slower than scipy.linalg.cho_factor since it fills
                # in zeros, but cho_factor may be deprecated at some future point (see
                # https://github.com/scipy/scipy/pull/24759), so just use cholesky; still add
                # the lower bool that cho_factor would output for use with cho_solve
                factorization = (
                    cholesky(lhs, lower=True, overwrite_a=overwrite_ab, check_finite=check_finite),
                    True
                )
            else:
                factorization = lu_factor(lhs, overwrite_a=overwrite_ab, check_finite=check_finite)

        return factorization

    def factorized_solve(self, factorization, rhs, overwrite_b=False, check_finite=False):
        """
        Solves ``A x = b`` given the factorization of ``A``.

        Parameters
        ----------
        factorization : Callable or tuple[np.ndarray, bool] or tuple[np.ndarray, np.ndarray]
            The factorization of ``A``, output by :meth:`~.PenalizedSystem2D.factorize`.
        rhs : array-like, shape (N,) or (N, M)
            The right-hand side of the equation.
        overwrite_b : bool, optional
            Whether to overwrite `rhs` when using any of the solvers. Default is False.
        check_finite : bool, optional
            Whether to check if the inputs are finite. Default is False.

        Returns
        -------
        output : numpy.ndarray, shape (N,) or (N, M)
            The solution to the linear system, `x`.

        """
        if callable(factorization):
            output = factorization(rhs)
        else:
            if self.symmetric:
                output = cho_solve(
                    factorization, rhs, overwrite_b=overwrite_b, check_finite=check_finite
                )
            else:
                output = lu_solve(
                    factorization, rhs, overwrite_b=overwrite_b, check_finite=check_finite
                )

        return output


class WhittakerSystem2D(PenalizedSystem2D):
    """
    Sets up and solves Whittaker smoothing using the analytical solution or eigendecomposition.

    Attributes
    ----------
    basis_r : numpy.ndarray, shape (N, P)
        The spline basis for the rows. Has a shape of (`N,` `P`), where `N` is the number of
        points in `x`, and `P` is the number of basis functions (equal to ``K - spline_degree - 1``
        or equivalently ``num_knots[0] + spline_degree[0] - 1``).
    basis_c : numpy.ndarray, shape (M, Q)
        The spline basis for the columns. Has a shape of (`M,` `Q`), where `M` is the number of
        points in `z`, and `Q` is the number of basis functions (equal to ``K - spline_degree - 1``
        or equivalently ``num_knots[1] + spline_degree[1] - 1``).
    coef : None or numpy.ndarray, shape (M,)
        The spline coefficients. Is None if :meth:`~PSpline2D.solve_pspline` has not been called
        at least once.

    References
    ----------
    Eilers, P., et al. Fast and compact smoothing on large multidimensional grids. Computational
    Statistics and Data Analysis, 2006, 50(1), 61-76.

    Biessy, G. Whittaker-Henderson smoothing revisited: A modern statistical framework for
    practical use. ASTIN Bulletin, 2025, 1-31.

    """

    def __init__(self, data_size, lam=1, diff_order=2, num_eigens=None, symmetric=True):
        """
        Initializes the penalized spline by calculating the basis and penalty.

        Parameters
        ----------
        data_size : Sequence[int, int]
            The number of data points for the system.
        lam : float or Sequence[int, int], optional
            The penalty factor applied to the difference matrix for the rows and columns,
            respectively. If a single value is given, both will use the same value. Larger
            values produce smoother results. Must be greater than 0. Default is 1.
        diff_order : int or Sequence[int, int], optional
            The difference order of the penalty for the rows and columns, respectively. If
            a single value is given, both will use the same value.
            Default is 2 (second order difference).
        num_eigens : int or Sequence[int, int] or None
            The number of eigenvalues for the rows and columns, respectively, to use
            for the eigendecomposition. If None, will solve the linear system using the full
            analytical solution, which is typically much slower.
        symmetric : bool, optional
            Whether the linear system is symmetric. Default is True.

        Raises
        ------
        ValueError
            Raised if `num_eigens` has a mixture of None and an integer.

        """
        # TODO should figure out a way to better merge PenalizedSystem2D, PSpline2D, and this class
        self.coef = None
        self._basis = None
        self._num_points = data_size
        num_eigens = _check_scalar(num_eigens, 2, fill_scalar=True)[0]
        if (num_eigens == np.array([None, None])).all():
            self._num_bases = data_size
            self._using_svd = False
        elif None in num_eigens:
            raise ValueError('eigenvalues must be None or non-None integers')
        else:
            self._num_bases = _check_scalar_variable(
                num_eigens, allow_zero=False, variable_name='eigenvalues', two_d=True, dtype=int
            )
            self._using_svd = True
        self.reset_diagonals(lam, diff_order, symmetric)

    @property
    def shape(self):
        """
        The shape of the data being fit by the penalized system.

        Returns
        -------
        tuple[int, int]
            The shape of the data that the system corresponds to.

        """
        return self._num_points

    def reset_diagonals(self, lam=1, diff_order=2, symmetric=True):
        """
        Resets the diagonals of the system and all of the attributes.

        Useful for reusing the penalized system for a different `lam` value.

        Parameters
        ----------
        lam : float or Sequence[int, int], optional
            The penalty factor applied to the difference matrix for the rows and columns,
            respectively. If a single value is given, both will use the same value. Larger
            values produce smoother results. Must be greater than 0. Default is 1.
        diff_order : int or Sequence[int, int], optional
            The difference order of the penalty for the rows and columns, respectively. If
            a single value is given, both will use the same value.
            Default is 2 (second order difference).
        symmetric : bool, optional
            Whether the linear system is symmetric. Default is True.

        """
        if not self._using_svd:
            super().reset_diagonals(lam, diff_order, symmetric)
            return

        self.diff_order = _check_scalar_variable(
            diff_order, allow_zero=False, variable_name='difference order', two_d=True, dtype=int
        )
        self.lam = _check_lam(lam, two_d=True)
        self.symmetric = symmetric

        values_rows, vectors_rows = self._calc_eigenvalues(
            self._num_points[0], self.diff_order[0], self._num_bases[0]
        )
        # TODO if all else matches, just calc the max eigens and use indexing for the lower one
        if (
            self.diff_order[0] == self.diff_order[1]
            and self._num_points[0] == self._num_points[1]
            and self._num_bases[0] == self._num_bases[1]
        ):
            values_columns, vectors_columns = values_rows, vectors_rows
        else:
            values_columns, vectors_columns = self._calc_eigenvalues(
                self._num_points[1], self.diff_order[1], self._num_bases[1]
            )
        # the eigenvalues are a diagonal matrix, so can simplify since
        # kron(diagonal, identity(N)) == np.repeat(diagonal, N) and
        # kron(identity(M), diaonal2) == np.tile(diagonal2, M)
        self.penalty_rows = np.repeat(self.lam[0] * values_rows, self._num_bases[1])
        self.penalty_columns = np.tile(self.lam[1] * values_columns, self._num_bases[0])
        # penalty is a (_num_bases[0] * _num_bases[1],) array
        self.penalty = self.penalty_rows + self.penalty_columns

        self.basis_r = vectors_rows
        self.basis_c = vectors_columns

        # TODO how much time is save by precomputaing G_r and G_c rather than computing
        # each iteration in solve? -> worth the memory usage?
        self._G_r = _face_splitting(self.basis_r)
        self._G_c = _face_splitting(self.basis_c)

    def _calc_eigenvalues(self, data_points, diff_order, num_eigens):
        """
        Calculate the eigenvalues and eigenvectors for the corresponding penalty matrix.

        Parameters
        ----------
        data_points : int
            The number of rows and columns of the square penalty matrix.
        diff_order : int
            The difference order of the penalty.
        num_eigens : int
            The number of smallest eigenvalues that will be used to represent the penalty matrix.

        Returns
        -------
        eigenvalues : np.ndarray, shape (`num_eigens`,)
            The eigenvalues of the penalty matrix for the corresponding difference order.
        eigenvectors : np.ndarray, shape (`data_points`, `num_eigens`)
            The eigenvectors for the penalty matrix.

        Raises
        ------
        ValueError
            Raised if the number of eigenvalues is greater than the number of data
            points or less than or equal to the difference order.

        Warns
        -----
        ParameterWarning
            If `num_eigens` is less than or equal to `diff_order`, a warning is issue since
            the diagonals of the resulting matrix will no longer be guaranteed to be
            positive-definite. Is also emitted if `num_eigens` is greater than 50 since
            for 2D baseline correction, less than 20 eigenvalues is typically required.

        Notes
        -----
        The lowest `diff_order` eigenvalues are supposed to be zero while they end up
        being ~ +- 1e-15, so their values are set to 0.

        The penalty matrix has a matrix rank (number of nonzero eigenvalues) of
        ``data_points - diff_order``. The lowest `diff_order` eigenvalues are all
        zero, so the system is not guaranteed to be positive definite when solving the
        penalized least squares fit unless all weights are >~ 1e-5 (just a guess, but
        the meaning is that weights must be some magnitude greater than zero), which is
        not guaranteed for all Whittaker-smoothing-based algorithms.

        Note that when `num_eigens` <= `diff_order`, the penalty becomes 0 due to the above,
        so it essentially becomes a weighted spline fit; since `lam` is not allowed to be 0,
        which would also cause this, then to maintain this convention, must not allow
        `num_eigens` <= `diff_order`.

        References
        ----------
        Biessy, G. Whittaker-Henderson smoothing revisited: A modern statistical framework for
        practical use. ASTIN Bulletin, 2025, 1-31.

        """
        penalty_bands = diff_penalty_diagonals(data_points, diff_order, lower_only=True)
        if num_eigens > data_points:
            raise ValueError((
                'The maximum number of eigenvalues cannot be greater '
                'than the number of data points.'
            ))
        elif num_eigens <= diff_order:
            raise ValueError(
                ('The number of eigenvalues must be greater than the difference order '
                 'or else the penalty is 0, which is not allowed')
            )
        elif num_eigens > 50:
            warnings.warn(
                ('For 2D baseline correction, typically only 5-20 eigenvalues are required to '
                 'fully approximate the baseline, and higher values will cause significant '
                 'slowdown'), ParameterWarning, stacklevel=2
            )

        if diff_order == 1:
            eigenvalues, eigenvectors = eigh_tridiagonal(
                penalty_bands[0], penalty_bands[1, :-1], select='i',
                select_range=(0, num_eigens - 1)
            )
        else:
            eigenvalues, eigenvectors = eig_banded(
                penalty_bands, lower=True, select='i',
                select_range=(0, num_eigens - 1), overwrite_a_band=True
            )

        # TODO do the corresponding eigenvectors in eigenvectors[:, :diff_order] need updated
        # too to match the resetting of the eigenvalues?
        eigenvalues[:diff_order] = 0

        return eigenvalues, eigenvectors

    def update_penalty(self, lam):
        if not self._using_svd:
            raise ValueError('Must call reset_diagonals if not using eigendecomposition')
        lam = _check_lam(lam, two_d=True)
        self.penalty_rows = (lam[0] / self.lam[0]) * self.penalty_rows
        self.penalty_columns = (lam[1] / self.lam[1]) * self.penalty_columns

        self.lam = lam
        self.penalty = self.penalty_rows + self.penalty_columns

    def same_basis(self, diff_order=2, num_eigens=None):
        """
        Sees if the current basis is equivalent to the input number of eigenvalues and diff order.

        Always returns False if the previous setup did not use eigendecomposition or if
        the input maximum number of eigenvalues is None.

        Parameters
        ----------
        diff_order : int or Sequence[int, int], optional
            The difference order of the penalty for the rows and columns, respectively. If
            a single value is given, both will use the same value.
            Default is 2 (second order difference).
        num_eigens : int or Sequence[int, int] or None
            The number of eigenvalues for the rows and columns, respectively, to use
            for the eigendecomposition. If None, will solve the linear system using the full
            analytical solution, which is typically much slower.

        Returns
        -------
        bool
            True if the input number of eigenvalues and difference order are equivalent to the
            current setup for the object.

        """
        # TODO should give a way to update only one of the basis functions, which
        # would also need to update the penalty
        num_eigens = _check_scalar(num_eigens, 2, fill_scalar=True)[0]
        if (num_eigens == np.array([None, None])).all() or not self._using_svd:
            return False

        diff_order = _check_scalar_variable(
            diff_order, allow_zero=False, variable_name='difference order', two_d=True, dtype=int
        )

        num_eigens = _check_scalar_variable(
            num_eigens, allow_zero=False, variable_name='eigenvalues', two_d=True, dtype=int
        )
        return (
            np.array_equal(diff_order, self.diff_order)
            and np.array_equal(num_eigens, self._num_bases)
        )

    def reset_penalty(self, lam=1, diff_order=2):
        """
        Resets the penalty of the system and all of the attributes.

        Useful for reusing the penalty diagonals without having to recalculate the spline basis.

        Parameters
        ----------
        lam : float or Sequence[float, float], optional
            The penalty factor applied to the difference matrix. Larger values produce
            smoother results. Must be greater than 0. Default is 1.
        diff_order : int or Sequence[int, int], optional
            The difference order of the penalty. Default is 2 (second order difference).

        """
        # TODO is this even needed?
        self.reset_diagonals(lam, diff_order)

    def _make_btwb(self, weights):
        """Computes ``Basis.T @ Weights @ Basis`` using a more efficient method.

        Returns
        -------
        F : numpy.ndarray
            The computed result of ``B.T @ W @ B``.

        References
        ----------
        Eilers, P., et al. Fast and compact smoothing on large multidimensional grids. Computational
        Statistics and Data Analysis, 2006, 50(1), 61-76.

        """
        # do not save intermediate results since they are memory intensive for high number of bases
        # note to self: F is not sparse when the basis functions are eigenvectors since the
        # eigenvector matrices are fully dense; it is however symmetric and positive definite
        F = np.transpose(
                (self._G_r.T @ weights @ self._G_c).reshape(
                    (self._num_bases[0], self._num_bases[0], self._num_bases[1], self._num_bases[1])
                ),
                [0, 2, 1, 3]
            ).reshape(
                (self._num_bases[0] * self._num_bases[1], self._num_bases[0] * self._num_bases[1])
        )

        return F

    def solve(self, y, weights, penalty=None, rhs_extra=None):
        """
        Solves the coefficients for a weighted penalized spline.

        Solves the linear equation ``(B.T @ W @ B + P) c = B.T @ W @ y`` for the spline
        coefficients, `c`, given the spline basis, `B`, the weights (diagonal of `W`), the
        penalty `P`, and `y`, and returns the resulting spline, ``B @ c``. Attempts to
        calculate ``B.T @ W @ B`` and ``B.T @ W @ y`` as a banded system to speed up
        the calculation.

        Parameters
        ----------
        y : numpy.ndarray, shape (M, N)
            The y-values for fitting the spline.
        weights : numpy.ndarray, shape (M, N)
            The weights for each y-value.
        penalty : numpy.ndarray or scipy.sparse.spmatrix or scipy.sparse.sparray, optional
            The finite difference penalty matrix with shape (``M * N``, ``M * N``). Default
            is None, which will use the object's penalty.
        rhs_extra : float or numpy.ndarray, shape (``M * N``,), optional
            If supplied, `rhs_extra` will be added to the right hand side (``B.T @ W @ y``)
            of the equation before solving. Default is None, which adds nothing.

        Returns
        -------
        numpy.ndarray, shape (M, N)
            The spline, corresponding to ``B @ c``, where `c` are the solved spline
            coefficients and `B` is the spline basis.

        Notes
        -----
        Uses the more efficient algorithm from Eilers's paper, as a generalized linear array
        model, although the memory usage is higher than the straightforward method when the
        number of eigenvalues is high; however, it is significantly faster and memory efficient
        when the number of eigenvalues is lower, which will be the more typical use case.

        References
        ----------
        Eilers, P., et al. Fast and compact smoothing on large multidimensional grids. Computational
        Statistics and Data Analysis, 2006, 50(1), 61-76.

        """
        if not self._using_svd:
            return super().solve(y, weights, penalty, rhs_extra)

        rhs = (self.basis_r.T @ (weights * y) @ self.basis_c).ravel()
        if rhs_extra is not None:
            rhs = rhs + rhs_extra

        if penalty is None:
            penalty = self.penalty

        lhs = self._make_btwb(weights)
        np.fill_diagonal(lhs, lhs.diagonal() + penalty)
        assume_a = 'pos' if self.symmetric else 'gen'
        self.coef = solve(
            lhs, rhs, lower=True, overwrite_a=True, overwrite_b=True, check_finite=False,
            assume_a=assume_a
        )

        output = self.basis_r @ self.coef.reshape(self._num_bases) @ self.basis_c.T

        return output

    @property
    def basis(self):
        """
        The full spline basis matrix.

        This is a lazy implementation since the full basis is typically not needed for
        computations.

        Raises
        ------
        ValueError
            Raised if the object is not using eigendecomposition to solve the linear
            equation, in which case the basis matrix is the identity matrix.

        """
        if not self._using_svd:
            # Could maybe just make a basis using identities? But this should not be called
            # from outside so no reason to implement
            raise ValueError('No basis matrix when not using eigendecomposition')

        if self._basis is None:
            self._basis = np.kron(self.basis_r, self.basis_c)
        return self._basis

    def _calc_dof(self, weights):
        """
        Calculates the effective degrees of freedom for each eigenvalue.

        Parameters
        ----------
        weights : numpy.ndarray
            The weights array.

        Returns
        -------
        numpy.ndarray, shape (num_eigens[0], num_eigens[1])
            The effective degrees of freedom associated with each eigenvalue.

        Raises
        ------
        ValueError
            Raised if the WhittakerSystem2D object is not using eigendecomposition (was
            initialized with ``num_eigens=None``).

        References
        ----------
        Biessy, G. Whittaker-Henderson smoothing revisited: A modern statistical framework for
        practical use. ASTIN Bulletin, 2025, 1-31.

        """
        if not self._using_svd:
            raise ValueError(
                'Cannot calculate degrees of freedom when not using eigendecomposition'
            )
        lhs = self._make_btwb(weights)
        rhs = lhs.copy()
        np.fill_diagonal(lhs, lhs.diagonal() + self.penalty)
        dof = solve(
            lhs, rhs, lower=True, overwrite_a=True, overwrite_b=True, check_finite=False
        )

        return dof.diagonal().reshape(self._num_bases)
