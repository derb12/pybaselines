# -*- coding: utf-8 -*-
"""Tests for pybaselines.two_d._whittaker_utils.

@author: Donald Erb
Created on Dec. 11, 2021

"""

from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy.linalg import cholesky, eig_banded, lu_factor, solve
from scipy.sparse import issparse, kron
from scipy.sparse.linalg import spsolve

from pybaselines._banded_utils import diff_penalty_diagonals
from pybaselines._compat import csr_object, dia_object, diags, identity
from pybaselines.two_d import _spline_utils, _whittaker_utils
from pybaselines.utils import difference_matrix
from pybaselines.results import WhittakerResult2D

from ..base_tests import get_2dspline_inputs


@pytest.mark.parametrize('diff_order', (1, 2, 3, 4, (2, 3)))
@pytest.mark.parametrize('lam', (1e-2, 1e2, (1e1, 1e2)))
def test_penalized_system_solve(small_data2d, diff_order, lam):
    """Tests the solve method of a PenalizedSystem2D object."""
    *_, lam_x, lam_z, diff_order_x, diff_order_z = get_2dspline_inputs(
        lam=lam, diff_order=diff_order
    )

    num_bases = small_data2d.shape

    D1 = difference_matrix(num_bases[0], diff_order_x)
    D2 = difference_matrix(num_bases[1], diff_order_z)

    P1 = lam_x * kron(D1.T @ D1, identity(num_bases[1]))
    P2 = lam_z * kron(identity(num_bases[0]), D2.T @ D2)
    penalty = P1 + P2

    penalized_system = _whittaker_utils.PenalizedSystem2D(
        small_data2d.shape, lam=lam, diff_order=diff_order
    )

    weights = np.random.default_rng(0).normal(0.8, 0.05, small_data2d.size)
    weights = np.clip(weights, 1e-12, 1).astype(float, copy=False).ravel()

    penalty.setdiag(penalty.diagonal() + weights)

    expected_result = spsolve(penalty, weights * small_data2d.ravel())
    output = penalized_system.solve(small_data2d.ravel(), weights)

    assert_allclose(output.ravel(), expected_result, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize('diff_order', (1, 2, 3, 4, (2, 3)))
@pytest.mark.parametrize('lam', (1e-2, 1e2, (1e1, 1e2)))
def test_penalized_system_factorized_solve(small_data2d, diff_order, lam):
    """Tests the factorize and factorized_solve methods of a PenalizedSystem2D object."""
    *_, lam_x, lam_z, diff_order_x, diff_order_z = get_2dspline_inputs(
        lam=lam, diff_order=diff_order
    )

    num_bases = small_data2d.shape

    D1 = difference_matrix(num_bases[0], diff_order_x)
    D2 = difference_matrix(num_bases[1], diff_order_z)

    P1 = lam_x * kron(D1.T @ D1, identity(num_bases[1]))
    P2 = lam_z * kron(identity(num_bases[0]), D2.T @ D2)
    penalty = P1 + P2

    penalized_system = _whittaker_utils.PenalizedSystem2D(
        small_data2d.shape, lam=lam, diff_order=diff_order
    )

    weights = np.random.default_rng(0).normal(0.8, 0.05, small_data2d.size)
    weights = np.clip(weights, 1e-12, 1).astype(float, copy=False).ravel()

    penalty.setdiag(penalty.diagonal() + weights)
    expected_result = spsolve(penalty, weights * small_data2d.ravel())

    penalized_system.add_diagonal(weights)
    factorization = penalized_system.factorize(penalized_system.penalty)
    assert callable(factorization)

    output = penalized_system.factorized_solve(factorization, weights * small_data2d.ravel())

    assert_allclose(output.ravel(), expected_result, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize('diff_order', (1, 2, 3, 4, (2, 3)))
@pytest.mark.parametrize('lam', (1e-2, 1e2, (1e1, 1e2)))
def test_penalized_system_direct_solve(small_data2d, diff_order, lam):
    """Tests the direct_solve method of a PenalizedSystem2D object."""
    *_, lam_x, lam_z, diff_order_x, diff_order_z = get_2dspline_inputs(
        lam=lam, diff_order=diff_order
    )

    num_bases = small_data2d.shape

    D1 = difference_matrix(num_bases[0], diff_order_x)
    D2 = difference_matrix(num_bases[1], diff_order_z)

    P1 = lam_x * kron(D1.T @ D1, identity(num_bases[1]))
    P2 = lam_z * kron(identity(num_bases[0]), D2.T @ D2)
    penalty = P1 + P2

    penalized_system = _whittaker_utils.PenalizedSystem2D(
        small_data2d.shape, lam=lam, diff_order=diff_order
    )

    weights = np.random.default_rng(0).normal(0.8, 0.05, small_data2d.size)
    weights = np.clip(weights, 1e-12, 1).astype(float, copy=False).ravel()

    penalty.setdiag(penalty.diagonal() + weights)
    expected_result = spsolve(penalty, weights * small_data2d.ravel())

    penalized_system.add_diagonal(weights)

    output = penalized_system.direct_solve(
        penalized_system.penalty, weights * small_data2d.ravel()
    )

    assert_allclose(output.ravel(), expected_result, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize('diff_order', (1, 2, 3, [1, 3]))
@pytest.mark.parametrize('lam', (5, (3, 5)))
@pytest.mark.parametrize('symmetric', (True, False))
def test_penalized_system_setup(small_data2d, diff_order, lam, symmetric):
    """Ensure the PenalizedSystem2D setup is correct."""
    *_, lam_x, lam_z, diff_order_x, diff_order_z = get_2dspline_inputs(
        lam=lam, diff_order=diff_order
    )

    num_bases = small_data2d.shape

    D1 = difference_matrix(num_bases[0], diff_order_x)
    D2 = difference_matrix(num_bases[1], diff_order_z)

    P1 = lam_x * kron(D1.T @ D1, identity(num_bases[1]))
    P2 = lam_z * kron(identity(num_bases[0]), D2.T @ D2)
    penalty = P1 + P2

    penalized_system = _whittaker_utils.PenalizedSystem2D(
        small_data2d.shape, lam=lam, diff_order=diff_order, symmetric=symmetric
    )

    assert_array_equal(penalized_system._num_bases, num_bases)
    assert penalized_system.tot_bases == np.prod(num_bases)
    assert_array_equal(penalized_system.shape, num_bases)
    assert penalized_system.symmetric == symmetric

    assert issparse(penalized_system.penalty)
    assert_allclose(
        penalized_system.penalty.toarray(), penalty.toarray(), rtol=1e-12, atol=1e-12
    )

    assert_array_equal(penalized_system.diff_order, (diff_order_x, diff_order_z))
    assert_array_equal(penalized_system.lam, (lam_x, lam_z))


@pytest.mark.parametrize('diff_order', (0, -1, [0, 0], [1, 0], [0, 1], [-1, 1], [1, -1]))
def test_penalized_system_diff_order_fails(small_data2d, diff_order):
    """Ensures a difference order of less than 1 fails."""
    with pytest.raises(ValueError):
        _whittaker_utils.PenalizedSystem2D(small_data2d.shape, diff_order=diff_order)


@pytest.mark.parametrize('lam', (-2, 0, [-1, 1], [1, -1], [1, 0], [0, 1]))
def test_penalized_system_negative_lam_fails(small_data2d, lam):
    """Ensures a lam value less than or equal to 0 fails."""
    with pytest.raises(ValueError):
        _whittaker_utils.PenalizedSystem2D(small_data2d.shape, lam=lam)


@pytest.mark.parametrize('data_size', ((10, 10), (12, 51), (31, 14)))
@pytest.mark.parametrize('diff_order', (1, 2, 3, 4, (2, 3)))
def test_diff_penalty_matrix_2d_mask(data_size, diff_order):
    """Ensures mask is correctly propagated for diff_penalty_matrix_2d."""
    rows, cols = data_size
    rng = np.random.default_rng(1234)
    y = rng.normal(0., 0.5, data_size)
    mask = rng.choice([True, False], data_size, p=[0.3, 0.7])
    if isinstance(diff_order, int):
        diff_r = diff_order
        diff_c = diff_order
    else:
        diff_r, diff_c = diff_order

    # any point in the masked regions should propagate nan and be removed
    y_nan = np.where(mask, np.nan, y)
    diff_y_r = np.diff(y_nan, diff_r, axis=0)
    diff_y_c = np.diff(y_nan, diff_c, axis=1)
    nan_mask_r = np.isnan(diff_y_r)
    diff_y_r[nan_mask_r] = 0
    nan_mask_c = np.isnan(diff_y_c)
    diff_y_c[nan_mask_c] = 0

    D_rows = kron(difference_matrix(rows, diff_r, 'csc'), identity(cols))
    D_cols = kron(identity(rows), difference_matrix(cols, diff_c, 'csc'))
    expected_mat = (
        D_rows.T @ diags(~nan_mask_r.ravel(), dtype=int) @ D_rows
        + D_cols.T @ diags(~nan_mask_c.ravel(), dtype=int) @ D_cols
    )
    expected_matvec = D_rows.T @ diff_y_r.ravel() + D_cols.T @ diff_y_c.ravel()

    output = _whittaker_utils.diff_penalty_matrix_2d(data_size, diff_order=diff_order, mask=mask)
    matvec = output @ y.ravel()

    assert issparse(output)
    assert_allclose(output.toarray(), expected_mat.toarray(), rtol=0, atol=1e-16)
    assert_allclose(matvec, expected_matvec, rtol=5e-14, atol=1e-16)


@pytest.mark.parametrize('data_size', ((10, 10), (12, 51), (31, 14)))
@pytest.mark.parametrize('diff_order', (1, 2, 3, 4, (2, 3)))
def test_diff_penalty_matrix_2d_mask_fit_all(data_size, diff_order):
    """Ensures a mask that fits all points should exactly reproduce the penalty matrix."""
    rng = np.random.default_rng(1234)
    y = rng.normal(0., 0.5, data_size)
    mask = np.zeros_like(y, dtype=bool)

    expected_mat = _whittaker_utils.diff_penalty_matrix_2d(data_size, diff_order=diff_order)
    expected_matvec = expected_mat @ y.ravel()

    output = _whittaker_utils.diff_penalty_matrix_2d(data_size, diff_order=diff_order, mask=mask)
    matvec = output @ y.ravel()

    assert issparse(output)
    assert_allclose(output.toarray(), expected_mat.toarray(), rtol=0, atol=1e-16)
    # NOTE no clue why the two matvecs have such a large rtol difference when the two
    # matrices are the exact same...
    assert_allclose(matvec, expected_matvec, rtol=5e-13, atol=1e-16)


@pytest.mark.parametrize('diff_order', (1, 2, 3, [1, 3]))
@pytest.mark.parametrize('lam', (5, (3, 5)))
def test_compare_to_psplines(data_fixture2d, lam, diff_order):
    """
    Ensures 2D Whittaker and PSpline outputs are the same for specific condition.

    If the number of basis functions for splines is equal to the number of data points, and
    the spline degree is set to 0, then the spline basis becomes the identity function
    and should produce the same analytical equation as Whittaker smoothing.

    Since the 2D PSpline case is known from Eiler's paper, and the implementation of
    2D Whittaker smoothing in pybaselines was adapted from that, need to verify the Whittaker
    smoothing implementation.

    """
    x, z, y = data_fixture2d

    spline_basis = _spline_utils.SplineBasis2D(
        x, z, num_knots=(len(x) + 1, len(z) + 1), spline_degree=0, check_finite=False
    )
    pspline = _spline_utils.PSpline2D(spline_basis, lam=lam, diff_order=diff_order)

    # sanity check to ensure it was set up correctly
    assert_array_equal(spline_basis.basis_r.shape, (len(x), len(x)))
    assert_array_equal(spline_basis.basis_c.shape, (len(z)), len(z))

    whittaker_system = _whittaker_utils.PenalizedSystem2D(
        y.shape, lam=lam, diff_order=diff_order
    )

    weights = np.random.default_rng(0).normal(0.8, 0.05, y.shape)
    weights = np.clip(weights, 1e-12, 1).astype(float, copy=False)

    spline_output = pspline.solve(y, weights=weights)
    whittaker_output = whittaker_system.solve(y.ravel(), weights=weights.ravel())

    assert_allclose(whittaker_output.reshape(y.shape), spline_output, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('diff_order', (1, 2, 3, 4))
def test_penalized_system_add_penalty(diff_order):
    """Tests adding a penalty to a PenalizedSystem2D."""
    data_size = (40, 51)
    lam = 5

    whittaker_system = _whittaker_utils.PenalizedSystem2D(
        data_size, lam=lam, diff_order=diff_order
    )
    added_penalty = 5 * identity(np.prod(data_size))

    expected_output = (added_penalty + whittaker_system.penalty).toarray()
    expected_diagonal = expected_output.diagonal()

    output = whittaker_system.add_penalty(added_penalty)

    assert_allclose(output.toarray(), expected_output, rtol=1e-12, atol=1e-13)
    # should also modify the penalty attribute
    assert_allclose(whittaker_system.penalty.toarray(), expected_output, rtol=1e-12, atol=1e-13)
    # and the main diagonal
    assert_allclose(whittaker_system.main_diagonal, expected_diagonal, rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize('sparse_input', (True, False))
def test_face_splitting(sparse_input):
    """Ensures the face-splitting algorithms works as intended."""
    basis = np.array([
        [1., 2, 3],
        [4, 5, 6],
        [7, 8, 9],
        [10, 11, 12]
    ])
    input_basis = csr_object(basis) if sparse_input else basis
    output = _whittaker_utils._face_splitting(input_basis)

    assert output.shape == (basis.shape[0], basis.shape[1]**2)
    assert issparse(output) == sparse_input

    expected_output = (
        np.kron(basis, np.ones((1, basis.shape[1])))
        * np.kron(np.ones((1, basis.shape[1])), basis)
    )
    assert_allclose(
        output.toarray() if sparse_input else output, expected_output, rtol=0, atol=1e-12
    )


@pytest.mark.parametrize('diff_order', (1, 2, 3, 4, (2, 3)))
@pytest.mark.parametrize('lam', (1e-2, 1e2, (1e1, 1e2)))
def test_whittaker_system_solve_no_eigenvalues(small_data2d, diff_order, lam):
    """Tests solve method of WhittakerSystem2D when not using SVD."""
    *_, lam_x, lam_z, diff_order_x, diff_order_z = get_2dspline_inputs(
        lam=lam, diff_order=diff_order
    )

    num_bases = small_data2d.shape

    D1 = difference_matrix(num_bases[0], diff_order_x)
    D2 = difference_matrix(num_bases[1], diff_order_z)

    P1 = lam_x * kron(D1.T @ D1, identity(num_bases[1]))
    P2 = lam_z * kron(identity(num_bases[0]), D2.T @ D2)
    penalty = P1 + P2

    penalized_system = _whittaker_utils.WhittakerSystem2D(
        small_data2d.shape, lam=lam, diff_order=diff_order, num_eigens=None
    )
    assert penalized_system.coef is None

    weights = np.random.default_rng(0).normal(0.8, 0.05, small_data2d.size)
    weights = np.clip(weights, 1e-12, 1).astype(float, copy=False).ravel()

    penalty.setdiag(penalty.diagonal() + weights)

    expected_result = spsolve(penalty, weights * small_data2d.ravel())
    output = penalized_system.solve(small_data2d.ravel(), weights)

    # coef should not be updated since not using eigendecomposition
    assert penalized_system.coef is None

    assert_allclose(output.ravel(), expected_result, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize('diff_order', (1, 2, 3, 4, (2, 3)))
@pytest.mark.parametrize('lam', (1e-2, 1e2, (1e1, 1e2)))
def test_whittaker_system_factorized_solve_no_eigenvalues(small_data2d, diff_order, lam):
    """Tests factorziation and factorized_solve methods of WhittakerSystem2D when not using SVD."""
    *_, lam_x, lam_z, diff_order_x, diff_order_z = get_2dspline_inputs(
        lam=lam, diff_order=diff_order
    )

    num_bases = small_data2d.shape

    D1 = difference_matrix(num_bases[0], diff_order_x)
    D2 = difference_matrix(num_bases[1], diff_order_z)

    P1 = lam_x * kron(D1.T @ D1, identity(num_bases[1]))
    P2 = lam_z * kron(identity(num_bases[0]), D2.T @ D2)
    penalty = P1 + P2

    penalized_system = _whittaker_utils.WhittakerSystem2D(
        small_data2d.shape, lam=lam, diff_order=diff_order, num_eigens=None
    )
    assert penalized_system.coef is None

    weights = np.random.default_rng(0).normal(0.8, 0.05, small_data2d.size)
    weights = np.clip(weights, 1e-12, 1).astype(float, copy=False).ravel()

    penalty.setdiag(penalty.diagonal() + weights)
    expected_result = spsolve(penalty, weights * small_data2d.ravel())

    penalized_system.add_diagonal(weights)
    factorization = penalized_system.factorize(penalized_system.penalty)
    assert callable(factorization)
    output = penalized_system.factorized_solve(factorization, weights * small_data2d.ravel())

    assert_allclose(output.ravel(), expected_result, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize('diff_order', (1, 2, 3, 4, (2, 3)))
@pytest.mark.parametrize('lam', (1e-2, 1e2, (1e1, 1e2)))
def test_whittaker_system_direct_solve_no_eigenvalues(small_data2d, diff_order, lam):
    """Tests direct_solve method of WhittakerSystem2D when not using SVD."""
    *_, lam_x, lam_z, diff_order_x, diff_order_z = get_2dspline_inputs(
        lam=lam, diff_order=diff_order
    )

    num_bases = small_data2d.shape

    D1 = difference_matrix(num_bases[0], diff_order_x)
    D2 = difference_matrix(num_bases[1], diff_order_z)

    P1 = lam_x * kron(D1.T @ D1, identity(num_bases[1]))
    P2 = lam_z * kron(identity(num_bases[0]), D2.T @ D2)
    penalty = P1 + P2

    penalized_system = _whittaker_utils.WhittakerSystem2D(
        small_data2d.shape, lam=lam, diff_order=diff_order, num_eigens=None
    )
    assert penalized_system.coef is None

    weights = np.random.default_rng(0).normal(0.8, 0.05, small_data2d.size)
    weights = np.clip(weights, 1e-12, 1).astype(float, copy=False).ravel()

    penalty.setdiag(penalty.diagonal() + weights)
    expected_result = spsolve(penalty, weights * small_data2d.ravel())

    penalized_system.add_diagonal(weights)
    output = penalized_system.direct_solve(
        penalized_system.penalty, weights * small_data2d.ravel()
    )

    assert_allclose(output.ravel(), expected_result, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize('diff_order', (1, 2, 3, [1, 3]))
@pytest.mark.parametrize('lam', (5, (3, 5)))
@pytest.mark.parametrize('symmetric', (True, False))
def test_whittaker_system_setup_no_eigenvalues(small_data2d, diff_order, lam, symmetric):
    """Ensure the WhittakerSystem2D setup is correct when not using eigendecomposition."""
    *_, lam_x, lam_z, diff_order_x, diff_order_z = get_2dspline_inputs(
        lam=lam, diff_order=diff_order
    )

    num_bases = small_data2d.shape

    D1 = difference_matrix(num_bases[0], diff_order_x)
    D2 = difference_matrix(num_bases[1], diff_order_z)

    P1 = lam_x * kron(D1.T @ D1, identity(num_bases[1]))
    P2 = lam_z * kron(identity(num_bases[0]), D2.T @ D2)
    penalty = P1 + P2

    penalized_system = _whittaker_utils.WhittakerSystem2D(
        small_data2d.shape, lam=lam, diff_order=diff_order, num_eigens=None, symmetric=symmetric
    )

    assert_array_equal(penalized_system._num_bases, num_bases)
    assert penalized_system.tot_bases == np.prod(num_bases)
    assert_array_equal(penalized_system.shape, num_bases)
    assert penalized_system.symmetric == symmetric
    assert issparse(penalized_system.penalty)
    assert_allclose(
        penalized_system.penalty.toarray(), penalty.toarray(), rtol=1e-12, atol=1e-12
    )

    assert_array_equal(penalized_system.diff_order, (diff_order_x, diff_order_z))
    assert_array_equal(penalized_system.lam, (lam_x, lam_z))


def check_orthogonality(eigenvectors):
    """
    Ensures each eigenvector is orthogonal to all other eigenvectors.

    Orthogonality should be ensured from the corresponding SciPy eigensolvers, but
    check to be sure.
    """
    for i, col in enumerate(eigenvectors.T):
        for j, col_2 in enumerate(eigenvectors.T):
            if i == j:
                continue
            assert_allclose(np.dot(col, col_2), 0, rtol=0, atol=1e-13)


@pytest.mark.parametrize('num_eigens', (5, 8, (5, 8)))
@pytest.mark.parametrize('diff_order', (1, 2, 3, [1, 3]))
@pytest.mark.parametrize('lam', (5, (3, 5)))
@pytest.mark.parametrize('symmetric', (True, False))
def test_whittaker_system_setup_eigenvalues(data_fixture2d, num_eigens, diff_order, lam,
                                            symmetric):
    """Ensure the WhittakerSystem2D setup is correct when using eigendecomposition."""
    x, z, y = data_fixture2d
    (
        num_eigens_r, num_eigens_c, _, _,
        lam_r, lam_c, diff_order_r, diff_order_c
    ) = get_2dspline_inputs(num_knots=num_eigens, lam=lam, diff_order=diff_order)

    whittaker_system = _whittaker_utils.WhittakerSystem2D(
        y.shape, lam=lam, diff_order=diff_order, num_eigens=num_eigens, symmetric=symmetric
    )

    assert_array_equal(whittaker_system._num_bases, (num_eigens_r, num_eigens_c))
    assert_array_equal(whittaker_system.tot_bases, np.prod((num_eigens_r, num_eigens_c)))
    assert_array_equal(whittaker_system.shape, y.shape)
    assert whittaker_system.symmetric == symmetric

    eigenvalues_rows, expected_basis_rows = eig_banded(
        diff_penalty_diagonals(y.shape[0], diff_order_r, lower_only=True),
        lower=True, overwrite_a_band=True, select='i', select_range=(0, num_eigens_r - 1)
    )
    check_orthogonality(expected_basis_rows)

    eigenvalues_rows[:diff_order_r] = 0
    penalty_rows = kron(
        lam_r * dia_object((eigenvalues_rows, 0), shape=(num_eigens_r, num_eigens_r)),
        identity(num_eigens_c)
    )
    eigenvalues_cols, expected_basis_cols = eig_banded(
        diff_penalty_diagonals(y.shape[1], diff_order_c, lower_only=True),
        lower=True, overwrite_a_band=True, select='i', select_range=(0, num_eigens_c - 1)
    )
    check_orthogonality(expected_basis_cols)

    eigenvalues_cols[:diff_order_c] = 0
    penalty_cols = kron(
        identity(num_eigens_r),
        lam_c * dia_object((eigenvalues_cols, 0), shape=(num_eigens_c, num_eigens_c))
    )
    expected_basis = np.kron(expected_basis_rows, expected_basis_cols)

    assert whittaker_system.penalty.shape == (num_eigens_r * num_eigens_c,)
    assert_allclose(
        whittaker_system.penalty, (penalty_rows + penalty_cols).diagonal(), rtol=1e-12, atol=1e-12
    )
    # TODO comparing the non-absolute values of the coefficients fails for diff_order=1 since
    # that uses eigh_tridiagonal; the only difference is that the eigenvectors are
    # -1 * eigenvectors of eig_banded for the first `diff_order` eigenvectors; this does
    # not affect the calculated baselines, nor the degree of freedom calculation, so is
    # it worth "fixing"?
    if 1 in (diff_order_r, diff_order_c):
        assert_allclose(
            np.abs(whittaker_system.basis_r), np.abs(expected_basis_rows),
            rtol=1e-12, atol=1e-12
        )
        assert_allclose(
            np.abs(whittaker_system.basis_c), np.abs(expected_basis_cols),
            rtol=1e-12, atol=1e-12
        )
        assert_allclose(
            np.abs(whittaker_system.basis), np.abs(expected_basis),
            rtol=1e-12, atol=1e-12
        )
    else:
        assert_allclose(
            whittaker_system.basis_r, expected_basis_rows,
            rtol=1e-12, atol=1e-12
        )
        assert_allclose(
            whittaker_system.basis_c, expected_basis_cols,
            rtol=1e-12, atol=1e-12
        )
        assert_allclose(
            whittaker_system.basis, expected_basis,
            rtol=1e-12, atol=1e-12
        )

    assert_array_equal(whittaker_system.diff_order, (diff_order_r, diff_order_c))
    assert_array_equal(whittaker_system.lam, (lam_r, lam_c))


@pytest.mark.parametrize('diff_order', (0, -1, [0, 0], [1, 0], [0, 1], [-1, 1], [1, -1]))
def test_whittaker_system_diff_order_fails(small_data2d, diff_order):
    """Ensures a difference order of less than 1 fails."""
    with pytest.raises(ValueError):
        _whittaker_utils.WhittakerSystem2D(
            small_data2d.shape, diff_order=diff_order, num_eigens=None
        )
    with pytest.raises(ValueError):
        _whittaker_utils.WhittakerSystem2D(
            small_data2d.shape, diff_order=diff_order, num_eigens=(5, 5)
        )


@pytest.mark.parametrize('lam', (-2, 0, [-1, 1], [1, -1], [1, 0], [0, 1]))
def test_whittaker_system_negative_lam_fails(small_data2d, lam):
    """Ensures a lam value less than or equal to 0 fails."""
    with pytest.raises(ValueError):
        _whittaker_utils.WhittakerSystem2D(small_data2d.shape, lam=lam, num_eigens=None)
    with pytest.raises(ValueError):
        _whittaker_utils.WhittakerSystem2D(
            small_data2d.shape, lam=lam, num_eigens=(5, 5)
        )


@pytest.mark.parametrize('num_eigens', (-2, 0, [-1, 10], [10, -1], [10, 0], [0, 10]))
def test_whittaker_system_negative_num_eigens_fails(small_data2d, num_eigens):
    """Ensures a num_eigens value less than or equal to 0 fails."""
    with pytest.raises(ValueError):
        _whittaker_utils.WhittakerSystem2D(
            small_data2d.shape, num_eigens=num_eigens
        )


@pytest.mark.parametrize('num_eigens', ([None, 5], [3, None], np.array([None, 6])))
def test_whittaker_system_None_and_nonNone_num_eigens_fails(small_data2d, num_eigens):
    """Ensures a num_eigens cannot mix None with a non-None value."""
    with pytest.raises(ValueError):
        _whittaker_utils.WhittakerSystem2D(
            small_data2d.shape, num_eigens=num_eigens
        )


def test_whittaker_system_too_many_num_eigens_fails():
    """Ensures a num_eigens value greater than the data size fails."""
    data_size = (30, 40)
    with pytest.raises(ValueError):
        _whittaker_utils.WhittakerSystem2D(data_size, num_eigens=(5, 41))
    with pytest.raises(ValueError):
        _whittaker_utils.WhittakerSystem2D(data_size, num_eigens=(31, 5))
    with pytest.raises(ValueError):
        _whittaker_utils.WhittakerSystem2D(data_size, num_eigens=(31, 41))


def test_whittaker_system_too_few_num_eigens_fails():
    """Ensures a num_eigens value less than or equal to diff_order fails."""
    data_size = (30, 40)
    diff_order = (3, 2)
    for num_eigens in ((3, 2), (4, 2), (4, 1), (3, 3), (2, 3)):
        with pytest.raises(ValueError):
            _whittaker_utils.WhittakerSystem2D(
                data_size, diff_order=diff_order, num_eigens=num_eigens
            )

    diff_order = (1, 2)
    for num_eigens in ((1, 2), (4, 2), (4, 1), (1, 3)):
        with pytest.raises(ValueError):
            _whittaker_utils.WhittakerSystem2D(
                data_size, diff_order=diff_order, num_eigens=num_eigens
            )


def test_whittaker_system_same_basis():
    """Ensures WhittakerSystem2D.same_basis works correctly."""
    data_size = (30, 35)
    num_eigens = (10, 15)
    diff_order = (2, 3)

    whittaker_system = _whittaker_utils.WhittakerSystem2D(
        data_size, num_eigens=num_eigens, diff_order=diff_order
    )

    assert whittaker_system.same_basis(diff_order, num_eigens)
    assert not whittaker_system.same_basis(diff_order[::-1], num_eigens)
    assert not whittaker_system.same_basis(diff_order, num_eigens[::-1])
    assert not whittaker_system.same_basis(2, num_eigens)
    assert not whittaker_system.same_basis(diff_order, 10)


@pytest.mark.parametrize('num_eigens', (5, 8, (5, 8)))
@pytest.mark.parametrize('diff_order', (1, 2, 3, (2, 3)))
@pytest.mark.parametrize('lam', (1e-2, 1e2, (1e1, 1e2)))
@pytest.mark.parametrize('symmetric', (True, False))
def test_whittaker_system_solve_eigenvalues(data_fixture2d, num_eigens, diff_order, lam,
                                            symmetric):
    """
    Tests the accuracy of the Whittaker system solver when using eigendecomposition.

    Uses the naive way to solve 2D Whittaker system as the expected result, which
    uses the flattened `y` and weight values, while pybaselines uses the second, more efficient
    method in Eiler's paper which directly uses the 2D `y` and weights.

    References
    ----------
    Eilers, P., et al. Fast and compact smoothing on large multidimensional grids. Computational
    Statistics and Data Analysis, 2006, 50(1), 61-76.

    """
    x, z, y = data_fixture2d
    (
        num_eigens_r, num_eigens_c, _, _,
        lam_x, lam_z, diff_order_x, diff_order_z
    ) = get_2dspline_inputs(num_knots=num_eigens, lam=lam, diff_order=diff_order)

    eigenvalues_rows, basis_r = eig_banded(
        diff_penalty_diagonals(y.shape[0], diff_order_x, lower_only=True),
        lower=True, overwrite_a_band=True, select='i', select_range=(0, num_eigens_r - 1)
    )
    penalty_rows = kron(
        lam_x * dia_object((eigenvalues_rows, 0), shape=(num_eigens_r, num_eigens_r)),
        identity(num_eigens_c)
    )

    eigenvalues_cols, basis_c = eig_banded(
        diff_penalty_diagonals(y.shape[1], diff_order_z, lower_only=True),
        lower=True, overwrite_a_band=True, select='i', select_range=(0, num_eigens_c - 1)
    )
    penalty_cols = kron(
        identity(num_eigens_r),
        lam_z * dia_object((eigenvalues_cols, 0), shape=(num_eigens_c, num_eigens_c))
    )
    penalty = penalty_rows + penalty_cols

    num_bases = (basis_r.shape[1], basis_c.shape[1])
    weights = np.random.default_rng(0).normal(0.8, 0.05, y.size)
    weights = np.clip(weights, 0, 1, dtype=float)

    basis = csr_object(np.kron(basis_r, basis_c))
    CWT = basis.multiply(
        np.repeat(weights.ravel(), num_bases[0] * num_bases[1]).reshape(len(x) * len(z), -1)
    ).T

    expected_coeffs = solve(
        (CWT @ basis + penalty).toarray(), CWT @ y.ravel(),
        lower=True, overwrite_a=True, overwrite_b=True, check_finite=False,
        assume_a='pos' if symmetric else 'gen'
    )
    expected_result = basis @ expected_coeffs

    whittaker_system = _whittaker_utils.WhittakerSystem2D(
        y.shape, lam=lam, diff_order=diff_order, num_eigens=num_eigens, symmetric=symmetric
    )

    assert whittaker_system.coef is None
    output = whittaker_system.solve(y, weights=weights.reshape(y.shape))

    assert_allclose(output.ravel(), expected_result, rtol=1e-8, atol=1e-8)
    # TODO comparing the non-absolute values of the coefficients fails for diff_order=1 since
    # that uses eigh_tridiagonal; the only difference is that the eigenvectors are
    # -1 * eigenvectors of eig_banded for the first `diff_order` eigenvectors; this does
    # not affect the calculated baselines, nor the degree of freedom calculation, so is
    # it worth "fixing"?
    if 1 in (diff_order_x, diff_order_z):
        assert_allclose(
            np.abs(whittaker_system.coef), np.abs(expected_coeffs), rtol=1e-8, atol=1e-8
        )
    else:
        assert_allclose(whittaker_system.coef, expected_coeffs, rtol=1e-8, atol=1e-8)

    # also ensure that the whittaker_systems's basis can use the solved coefficients
    basis_output = whittaker_system.basis @ whittaker_system.coef
    assert_allclose(basis_output, expected_result, rtol=1e-8, atol=1e-8)

    BT_W_B = CWT @ basis
    expected_dof = solve(
        (BT_W_B + penalty).toarray(), BT_W_B.toarray(), lower=True, overwrite_a=True,
        overwrite_b=True, check_finite=False, assume_a='gen'
    ).diagonal().reshape(num_bases)

    # and check the effective degrees of freedom are correct
    dof = whittaker_system._calc_dof(weights.reshape(y.shape))

    assert_allclose(dof, expected_dof, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize('num_eigens', (5, 8, (5, 8)))
@pytest.mark.parametrize('diff_order', (1, 2, 3, (2, 3)))
@pytest.mark.parametrize('lam', (1e-2, 1e2, (1e1, 1e2)))
@pytest.mark.parametrize('symmetric', (True, False))
def test_whittaker_system_factorized_solve_eigenvalues(data_fixture2d, num_eigens, diff_order, lam,
                                                       symmetric):
    """
    Tests the accuracy of the Whittaker system solver when using eigendecomposition.

    Uses the naive way to solve 2D Whittaker system as the expected result, which
    uses the flattened `y` and weight values, while pybaselines uses the second, more efficient
    method in Eiler's paper which directly uses the 2D `y` and weights.

    References
    ----------
    Eilers, P., et al. Fast and compact smoothing on large multidimensional grids. Computational
    Statistics and Data Analysis, 2006, 50(1), 61-76.

    """
    x, z, y = data_fixture2d
    (
        num_eigens_r, num_eigens_c, _, _,
        lam_x, lam_z, diff_order_x, diff_order_z
    ) = get_2dspline_inputs(num_knots=num_eigens, lam=lam, diff_order=diff_order)

    eigenvalues_rows, basis_r = eig_banded(
        diff_penalty_diagonals(y.shape[0], diff_order_x, lower_only=True),
        lower=True, overwrite_a_band=True, select='i', select_range=(0, num_eigens_r - 1)
    )
    penalty_rows = kron(
        lam_x * dia_object((eigenvalues_rows, 0), shape=(num_eigens_r, num_eigens_r)),
        identity(num_eigens_c)
    )

    eigenvalues_cols, basis_c = eig_banded(
        diff_penalty_diagonals(y.shape[1], diff_order_z, lower_only=True),
        lower=True, overwrite_a_band=True, select='i', select_range=(0, num_eigens_c - 1)
    )
    penalty_cols = kron(
        identity(num_eigens_r),
        lam_z * dia_object((eigenvalues_cols, 0), shape=(num_eigens_c, num_eigens_c))
    )
    penalty = penalty_rows + penalty_cols

    num_bases = (basis_r.shape[1], basis_c.shape[1])
    weights = np.random.default_rng(0).normal(0.8, 0.05, y.size)
    weights = np.clip(weights, 0, 1, dtype=float)

    basis = csr_object(np.kron(basis_r, basis_c))
    CWT = basis.multiply(
        np.repeat(weights.ravel(), num_bases[0] * num_bases[1]).reshape(len(x) * len(z), -1)
    ).T

    expected_coeffs = solve(
        (CWT @ basis + penalty).toarray(), CWT @ y.ravel(),
        lower=True, overwrite_a=True, overwrite_b=True, check_finite=False,
        assume_a='pos' if symmetric else 'gen'
    )

    whittaker_system = _whittaker_utils.WhittakerSystem2D(
        y.shape, lam=lam, diff_order=diff_order, num_eigens=num_eigens, symmetric=symmetric
    )
    assert whittaker_system.coef is None

    lhs = whittaker_system._make_btwb(weights.reshape(y.shape))
    np.fill_diagonal(lhs, lhs.diagonal() + whittaker_system.penalty)
    factorization = whittaker_system.factorize(lhs)
    if symmetric:
        expected_factorization = cholesky(lhs, lower=True)
        assert_allclose(factorization[0], expected_factorization, rtol=1e-12, atol=1e-12)
        assert factorization[1]  # should denote lower=True
    else:
        expected_factorization = lu_factor(lhs)
        assert_allclose(factorization[0], expected_factorization[0], rtol=1e-12, atol=1e-12)
        assert_allclose(factorization[1], expected_factorization[1], rtol=1e-12, atol=1e-12)

    rhs = (
        whittaker_system.basis_r.T @ (weights.reshape(y.shape) * y) @ whittaker_system.basis_c
    ).ravel()
    output = whittaker_system.factorized_solve(factorization, rhs)
    # TODO same concern about eigenvector signs as in test_whittaker_system_solve_eigenvalues
    if 1 in (diff_order_x, diff_order_z):
        assert_allclose(
            np.abs(output.ravel()), np.abs(expected_coeffs), rtol=1e-8, atol=1e-8
        )
    else:
        assert_allclose(output.ravel(), expected_coeffs, rtol=1e-8, atol=1e-8)

    # going through factorized_solve should not set coefficients
    assert whittaker_system.coef is None


@pytest.mark.parametrize('num_eigens', (5, 8, (5, 8)))
@pytest.mark.parametrize('diff_order', (1, 2, 3, (2, 3)))
@pytest.mark.parametrize('lam', (1e-2, 1e2, (1e1, 1e2)))
@pytest.mark.parametrize('symmetric', (True, False))
def test_whittaker_system_direct_solve_eigenvalues(data_fixture2d, num_eigens, diff_order, lam,
                                                   symmetric):
    """Tests direct_solve method of WhittakerSystem2D when using eigendecomposition."""
    x, z, y = data_fixture2d
    (
        num_eigens_r, num_eigens_c, _, _,
        lam_x, lam_z, diff_order_x, diff_order_z
    ) = get_2dspline_inputs(num_knots=num_eigens, lam=lam, diff_order=diff_order)

    eigenvalues_rows, basis_r = eig_banded(
        diff_penalty_diagonals(y.shape[0], diff_order_x, lower_only=True),
        lower=True, overwrite_a_band=True, select='i', select_range=(0, num_eigens_r - 1)
    )
    penalty_rows = kron(
        lam_x * dia_object((eigenvalues_rows, 0), shape=(num_eigens_r, num_eigens_r)),
        identity(num_eigens_c)
    )

    eigenvalues_cols, basis_c = eig_banded(
        diff_penalty_diagonals(y.shape[1], diff_order_z, lower_only=True),
        lower=True, overwrite_a_band=True, select='i', select_range=(0, num_eigens_c - 1)
    )
    penalty_cols = kron(
        identity(num_eigens_r),
        lam_z * dia_object((eigenvalues_cols, 0), shape=(num_eigens_c, num_eigens_c))
    )
    penalty = penalty_rows + penalty_cols

    num_bases = (basis_r.shape[1], basis_c.shape[1])
    weights = np.random.default_rng(0).normal(0.8, 0.05, y.size)
    weights = np.clip(weights, 0, 1, dtype=float)

    basis = csr_object(np.kron(basis_r, basis_c))
    CWT = basis.multiply(
        np.repeat(weights.ravel(), num_bases[0] * num_bases[1]).reshape(len(x) * len(z), -1)
    ).T

    expected_coeffs = solve(
        (CWT @ basis + penalty).toarray(), CWT @ y.ravel(),
        lower=True, overwrite_a=True, overwrite_b=True, check_finite=False, assume_a='pos'
    )

    whittaker_system = _whittaker_utils.WhittakerSystem2D(
        y.shape, lam=lam, diff_order=diff_order, num_eigens=num_eigens, symmetric=symmetric
    )
    assert whittaker_system.coef is None

    lhs = whittaker_system._make_btwb(weights.reshape(y.shape))
    np.fill_diagonal(lhs, lhs.diagonal() + whittaker_system.penalty)

    rhs = (
        whittaker_system.basis_r.T @ (weights.reshape(y.shape) * y) @ whittaker_system.basis_c
    ).ravel()
    output = whittaker_system.direct_solve(lhs, rhs)
    # TODO same concern about eigenvector signs as in test_whittaker_system_solve_eigenvalues
    if 1 in (diff_order_x, diff_order_z):
        assert_allclose(
            np.abs(output.ravel()), np.abs(expected_coeffs), rtol=1e-8, atol=1e-8
        )
    else:
        assert_allclose(output.ravel(), expected_coeffs, rtol=1e-8, atol=1e-8)

    # going through direct_solve should not set coefficients
    assert whittaker_system.coef is None


@pytest.mark.parametrize('num_eigens', (5, 8, (5, 8)))
@pytest.mark.parametrize('diff_order', (1, 2, 3, (2, 3)))
@pytest.mark.parametrize('lam', (1e-2, 1e2, (1e1, 1e2)))
@pytest.mark.parametrize('lam_new', (1e-2, 1e2, (1e1, 1e2)))
def test_whittaker_system_update_penalty(data_fixture2d, num_eigens, diff_order, lam, lam_new):
    """Ensures the update_penalty method correctly assigns the new lam values."""
    x, z, y = data_fixture2d
    _, _, _, _, lam_r_new, lam_c_new, _, _ = get_2dspline_inputs(lam=lam_new)

    (
        num_eigens_r, num_eigens_c, _, _,
        lam_r, lam_c, diff_order_r, diff_order_c
    ) = get_2dspline_inputs(num_knots=num_eigens, lam=lam, diff_order=diff_order)

    eigenvalues_rows, expected_basis_rows = eig_banded(
        diff_penalty_diagonals(y.shape[0], diff_order_r, lower_only=True),
        lower=True, overwrite_a_band=True, select='i', select_range=(0, num_eigens_r - 1)
    )
    eigenvalues_rows[:diff_order_r] = 0
    penalty_rows = kron(
        lam_r * dia_object((eigenvalues_rows, 0), shape=(num_eigens_r, num_eigens_r)),
        identity(num_eigens_c)
    )

    eigenvalues_cols, expected_basis_cols = eig_banded(
        diff_penalty_diagonals(y.shape[1], diff_order_c, lower_only=True),
        lower=True, overwrite_a_band=True, select='i', select_range=(0, num_eigens_c - 1)
    )
    eigenvalues_cols[:diff_order_c] = 0
    penalty_cols = kron(
        identity(num_eigens_r),
        lam_c * dia_object((eigenvalues_cols, 0), shape=(num_eigens_c, num_eigens_c))
    )

    whittaker_system = _whittaker_utils.WhittakerSystem2D(
        y.shape, lam=lam, diff_order=diff_order, num_eigens=num_eigens
    )

    assert_allclose(
        whittaker_system.penalty, (penalty_rows + penalty_cols).diagonal(),
        rtol=1e-12, atol=1e-12
    )

    whittaker_system.update_penalty(lam=lam_new)

    new_penalty_rows = (lam_r_new / lam_r) * penalty_rows
    new_penalty_cols = (lam_c_new / lam_c) * penalty_cols
    assert_allclose(
        whittaker_system.penalty, (new_penalty_rows + new_penalty_cols).diagonal(),
        rtol=1e-12, atol=1e-12
    )


@pytest.mark.parametrize('condition_enum', (0, 1, 2))
def test_WH_comparison(condition_enum):
    """
    Compares WhittakerSystem2D fit against the R package 'WH'.

    The R code to generate the values are::

        library(WH)

        options(digits=14)
        file_path = r"(unquoted file path here)"
        y = as.matrix(read.csv(file_path, header=FALSE))
        wts = matrix(1, nrow=nrow(y), ncol=ncol(y))
        # have to set dimnames for 2D WH
        x = 1:nrow(y)
        z = 1:ncol(y)
        dimnames(y) = list(x=x, y=z)
        dimnames(wts) = list(x=x, y=z)
        diff_lamEnum = matrix(
            c(c(0, 0), c(1, 0), c(0, 1)),
            nrow=3, byrow=TRUE
        )
        for (row in 1:nrow(diff_lamEnum)){
            condition = diff_lamEnum[row,]
            if (condition[2] == 0) {lam = c(0.2, 5)} else {lam = NULL}
            if (condition[1] == 0) {q = c(2, 2)} else {q = c(2, 3)}
            fit = WH(y=y, wt=wts, criterion="GCV", lambda=lam, q=q)

            # and save fit$y_hat
            print(c(fit$lambda, fit$diagnosis$GCV, fit$diagnosis$sum_edf, fit$diagnosis$dev))
        }

    using WH version 2.0.0 and R version 4.2.3.

    Note that the third condition used GCV to estimate the optimal lam in R, which is also
    used by the test "tests/two_d/test_optimizers.py::TestOptimizePLS::test_gcv" for
    `weight_enum=0`, so if updating this test, that test will likewise need updated.

    TODO: could use a version of 'WH' earlier than 2.0 to allow specifying number of eigenvalues
    for verifying those conditions as well.

    """
    conditions = (
        (0, 0),
        (1, 0),
        (0, 1)
    )
    diff_enum, lam_enum = conditions[condition_enum]
    edfs = (116.3338950573207, 125.6764917606480, 62.1372613567285)
    lam = (0.2, 5) if lam_enum == 0 else (1.2332564864854, 13.3316622498553)
    diff_order = 2 if diff_enum == 0 else (2, 3)

    x = np.linspace(-np.pi, np.pi, 20)
    z = np.linspace(-np.pi, np.pi, 30)
    X, Z = np.meshgrid(x, z, indexing='ij')
    y = (
        np.sin(X * 2) + 2 * np.sin(Z * 1.5) + Z
        + np.random.default_rng(0).normal(0, 1.8, X.shape)
    )
    weights = np.ones_like(y).ravel()

    system = _whittaker_utils.WhittakerSystem2D(
        y.shape, lam=lam, diff_order=diff_order, num_eigens=None
    )
    fit = system.solve(y.ravel(), weights).reshape(y.shape)

    expected_output = np.loadtxt(
        Path(__file__).parent.parent.joinpath(f'data/WH_2d_diff{diff_enum}_lam{lam_enum}.csv'),
        delimiter=','
    )
    assert_allclose(fit, expected_output, rtol=1e-13, atol=1e-13)

    edf = WhittakerResult2D(system, weights=weights).edf(n_samples=0)
    assert_allclose(edf, edfs[condition_enum], rtol=1e-13, atol=1e-13)


def test_WH_weighted_comparison():
    """
    Compares weighted WhittakerSystem2D fit against the R package 'WH'.

    Same R code as `test_WH_comparison` except sets
    ``wts[5:15, 5:20] = 0`` before fitting, only uses `diff_order=2`, and uses
    GCV to calculate `lam`. Used WH version 2.0.0 and R version 4.2.3.

    Note that this used GCV to estimate the optimal lam in R, which is also used
    by the test "tests/two_d/test_optimizers.py::TestOptimizePLS::test_gcv" for
    `weight_enum=1`, so if updating this test, that test will likewise need updated.

    """
    lam = (0.80786890014324, 7.50207598382595)
    diff_order = 2

    x = np.linspace(-np.pi, np.pi, 20)
    z = np.linspace(-np.pi, np.pi, 30)
    X, Z = np.meshgrid(x, z, indexing='ij')
    y = (
        np.sin(X * 2) + 2 * np.sin(Z * 1.5) + Z
        + np.random.default_rng(0).normal(0, 1.8, X.shape)
    )
    weights = np.ones_like(y)
    weights[4:15, 4:20] = 0
    weights = weights.ravel()

    system = _whittaker_utils.WhittakerSystem2D(
        y.shape, lam=lam, diff_order=diff_order, num_eigens=None
    )
    fit = system.solve(y.ravel(), weights).reshape(y.shape)

    expected_output = np.loadtxt(
        Path(__file__).parent.parent.joinpath('data/WH_2d_wt0.csv'), delimiter=','
    )
    assert_allclose(fit, expected_output, rtol=1e-13, atol=1e-13)

    edf = WhittakerResult2D(system, weights=weights).edf(n_samples=0)
    assert_allclose(edf, 61.69595832034477, rtol=1e-13, atol=1e-13)
