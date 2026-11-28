# tests/test_metric.py — Low-dim-RF
#
# Status: APPLIED 28 Nov 2026 on branch fix/kl-singular-guard-and-type-validation.
# CPU-only. Covers calculate_mmd, kl_divergence_gaussians and calculate_kde_tv
# from metric.py on synthetic low-rank Gaussian samples.
#
# Adaptations vs the proposed test_metric-proposal.py (recorded, not hidden):
# 1. Same-subspace fixture: the proposal called make_low_rank_samples twice
#    with one rng, which drew a DIFFERENT random subspace for X and Y, so
#    "identical distributions" were actually on different 2D planes and the
#    MMD/KDE-TV identical tests failed on unpatched code (MMD2 0.1119,
#    KDE-TV 1.0). The fixture now takes a shared basis A so identical really
#    means identical, and shifts are taken inside the shared subspace (a
#    shift with an off-plane component makes each distribution's own
#    covariance singular inside the PCA-projected space, which is a
#    limitation of calculate_kde_tv's pooled-rank guard, out of scope here).
# 2. Singular-KL test: the proposal expected a FINITE KL (the projection
#    fix's behaviour) and was marked xfail. The fix applied here is GLM's
#    inf-return (KL = +inf for a degenerate Q), so the test now asserts
#    kl == inf on an exactly singular cov_q (np.diag([1,1,0])), with the
#    xfail marker removed. The projection patch remains the documented
#    alternative in fixes/roy/metric-inv-guard-proposal.patch.
# 3. Bounds calibrated on the first run against the patched code (values
#    recorded in the build log, fixes/roy/BUILD-LOG.md); they are measured,
#    not design choices.
#
# Run: cd <repo root> && python -m pytest tests/test_metric.py -v

import numpy as np
import pytest

from metric import calculate_kde_tv, calculate_mmd, kl_divergence_gaussians


def low_rank_basis(rng, ambient_dim=10, rank=2):
    """Orthonormal basis (ambient_dim, rank) for one shared subspace."""
    A, _ = np.linalg.qr(rng.standard_normal((ambient_dim, rank)))
    return A


def make_low_rank_samples(rng, n=400, ambient_dim=10, rank=2, mean=None,
                          scale=1.0, A=None):
    """n samples of a rank-`rank` Gaussian embedded in R^ambient_dim.

    Z ~ N(0, I_rank); X = Z @ A.T with A a fixed (ambient_dim, rank) matrix
    with orthonormal columns, so cov(X) has rank `rank` by construction.
    Pass the SAME A for two samples that must share a distribution.
    """
    if A is None:
        A = low_rank_basis(rng, ambient_dim, rank)
    Z = rng.standard_normal((n, rank)) * scale
    X = Z @ A.T
    if mean is not None:
        X = X + np.asarray(mean)
    return X


def low_rank_cov(rng, ambient_dim=10, rank=2, scale=1.0):
    """A rank-`rank` covariance matching make_low_rank_samples' construction."""
    A, _ = np.linalg.qr(rng.standard_normal((ambient_dim, rank)))
    return (scale ** 2) * (A @ A.T)


# ---------------------------------------------------------------------------
# calculate_mmd
# ---------------------------------------------------------------------------


def test_mmd_identical_distributions_near_zero():
    rng = np.random.default_rng(0)
    A = low_rank_basis(rng)
    X = make_low_rank_samples(rng, A=A)
    Y = make_low_rank_samples(rng, A=A)
    mmd2 = calculate_mmd(X, Y)
    assert mmd2 >= 0.0
    # Same subspace, same distribution: unbiased MMD^2 concentrates near 0.
    # Bound calibrated on first run (observed 0.0).
    assert mmd2 < 0.05


def test_mmd_shifted_distributions_positive():
    rng = np.random.default_rng(1)
    A = low_rank_basis(rng)
    X = make_low_rank_samples(rng, A=A)
    # Shift inside the shared subspace so the comparison stays on-plane.
    Y = make_low_rank_samples(rng, mean=3.0 * A[:, 0], A=A)
    assert calculate_mmd(X, Y) > 0.05


def test_mmd_symmetric_and_finite():
    rng = np.random.default_rng(2)
    A = low_rank_basis(rng)
    X = make_low_rank_samples(rng, A=A)
    Y = make_low_rank_samples(rng, mean=1.0 * A[:, 0], A=A)
    assert np.isfinite(calculate_mmd(X, Y))
    assert calculate_mmd(X, Y) == pytest.approx(calculate_mmd(Y, X))


# ---------------------------------------------------------------------------
# kl_divergence_gaussians
# ---------------------------------------------------------------------------


def test_kl_identical_gaussians_is_zero():
    rng = np.random.default_rng(3)
    mean = np.zeros(5)
    cov = np.eye(5)
    assert kl_divergence_gaussians(mean, cov, mean, cov) == pytest.approx(0.0)


def test_kl_matches_known_1d_value():
    # P = N(0, 1), Q = N(1, 1): KL = 0.5.
    # Closed form: 0.5 * (tr(Sq^-1 Sp) + (mq-mp)^T Sq^-1 (mq-mp) - d
    #                     + log(det Sq / det Sp)) = 0.5 * (1 + 1 - 1 + 0) = 0.5.
    mean_p = np.array([0.0])
    cov_p = np.array([[1.0]])
    mean_q = np.array([1.0])
    cov_q = np.array([[1.0]])
    assert kl_divergence_gaussians(mean_p, cov_p, mean_q, cov_q) == pytest.approx(0.5)


def test_kl_is_asymmetric():
    mean_p = np.zeros(2)
    cov_p = np.eye(2)
    mean_q = np.array([1.0, 0.0])
    cov_q = 2.0 * np.eye(2)
    kl_pq = kl_divergence_gaussians(mean_p, cov_p, mean_q, cov_q)
    kl_qp = kl_divergence_gaussians(mean_q, cov_q, mean_p, cov_p)
    assert kl_pq >= 0.0 and kl_qp >= 0.0
    assert kl_pq != pytest.approx(kl_qp)


def test_kl_singular_low_rank_covariance_is_inf():
    # The repo's own data are low-rank by design, so a singular cov is the
    # normal case here, not an edge case. With the inf-return guard, a
    # degenerate cov_q gives D_KL(P || Q) = +inf (the mathematically
    # correct value: Q's support is a strict subspace of P's), instead of
    # a LinAlgError crash from np.linalg.inv. Uses an exactly singular
    # cov_q (a numerically near-singular one can invert by accident).
    mean_p = np.zeros(3)
    mean_q = np.zeros(3)
    cov_p = np.eye(3)
    cov_q = np.diag([1.0, 1.0, 0.0])
    kl = kl_divergence_gaussians(mean_p, cov_p, mean_q, cov_q)
    assert kl == np.inf


def test_kl_full_rank_unchanged_by_guard():
    # Regression: on invertible inputs the guard is a no-op. Value is the
    # pre-patch reference, recorded before the fix landed.
    rng = np.random.default_rng(0)
    A = rng.standard_normal((5, 5))
    cov_p = A @ A.T + 0.5 * np.eye(5)
    cov_q = A @ A.T + np.eye(5)
    assert kl_divergence_gaussians(
        np.zeros(5), cov_p, np.ones(5), cov_q
    ) == pytest.approx(1.6871473287051435)


# ---------------------------------------------------------------------------
# calculate_kde_tv
# ---------------------------------------------------------------------------


def test_kde_tv_identical_distributions_small():
    rng = np.random.default_rng(5)
    A = low_rank_basis(rng)
    X = make_low_rank_samples(rng, A=A)
    Y = make_low_rank_samples(rng, A=A)
    tv = calculate_kde_tv(X, Y)
    assert 0.0 <= tv <= 1.0
    # Same subspace, same distribution: estimate should be small. Bound
    # calibrated on first run (observed 0.107).
    assert tv < 0.35


def test_kde_tv_shifted_distributions_larger():
    rng = np.random.default_rng(6)
    A = low_rank_basis(rng)
    X = make_low_rank_samples(rng, A=A)
    Y_same = make_low_rank_samples(rng, A=A)
    Y_shift = make_low_rank_samples(rng, mean=4.0 * A[:, 0], A=A)
    # Relative assertion: well-separated distributions must score higher
    # than two samples of the same distribution. More robust than an
    # absolute threshold for a noisy KDE estimator.
    assert calculate_kde_tv(X, Y_shift) > calculate_kde_tv(X, Y_same)


def test_kde_tv_handles_singular_covariance():
    # Low-rank samples have exactly singular sample covariance. This is the
    # case calculate_kde_tv already guards by PCA projection (metric.py
    # lines 192-204); the test pins that behaviour.
    rng = np.random.default_rng(7)
    A = low_rank_basis(rng)
    X = make_low_rank_samples(rng, A=A)
    Y = make_low_rank_samples(rng, A=A)
    tv = calculate_kde_tv(X, Y)
    assert np.isfinite(tv)
    assert 0.0 <= tv <= 1.0
