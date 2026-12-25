import numpy as np
import pytest
from mmimo import (crandn, hardening_stats, favourable_stats, ergodic_rates,
                   mr_lower_bound, zf_lower_bound, zf_mean_inverse,
                   uatf_mr_sinr, uatf_mr_sinr_mc, contamination_limit,
                   power_scaling_limit)

BETA = np.array([[1.0, 0.5, 0.3], [0.1, 0.2, 0.05], [0.05, 0.1, 0.2]])


@pytest.mark.parametrize("M", [16, 128])
def test_channel_hardening_variance_is_one_over_M(M):
    rng = np.random.default_rng(M)
    m, v = hardening_stats(M, 40000, rng)
    assert abs(m - 1) < 4 * np.sqrt(1 / M / 40000)
    assert abs(v * M - 1) < 0.05


@pytest.mark.parametrize("M", [16, 128])
def test_favourable_propagation(M):
    rng = np.random.default_rng(1 + M)
    assert abs(favourable_stats(M, 40000, rng) * M - 1) < 0.04


@pytest.mark.parametrize("M,K,snr", [(32, 8, 1.0), (128, 16, 0.1), (64, 10, 10.0)])
def test_ergodic_rates_respect_closed_form_bounds_and_order(M, K, snr):
    rng = np.random.default_rng(2)
    r = ergodic_rates(M, K, snr, 1500, rng)
    mr_lb, zf_lb = mr_lower_bound(M, K, snr), zf_lower_bound(M, K, snr)
    assert mr_lb <= r["mr"] < mr_lb + 0.15
    assert zf_lb <= r["zf"] < zf_lb + 0.05
    assert r["mmse"] >= r["zf"] - 1e-9 and r["mmse"] >= r["mr"]


def test_zf_inverse_diagonal_mean():
    rng = np.random.default_rng(3)
    M, K = 40, 6
    H = crandn(rng, 20000, M, K)
    x = 1.0 / np.real(np.linalg.inv(np.conj(np.swapaxes(H, 1, 2)) @ H)[:, 0, 0])
    # Gamma(M - K + 1, 1): mean and variance both M - K + 1
    n = zf_mean_inverse(M, K)
    assert abs(x.mean() - n) < 4 * np.sqrt(n / 20000)
    assert abs(x.var() / n - 1) < 0.05


@pytest.mark.parametrize("M", [16, 100])
def test_uatf_closed_form_matches_definition(M):
    rng = np.random.default_rng(4 + M)
    a = uatf_mr_sinr(M, BETA, p=1.0, s2=1.0, tau=3)
    b = uatf_mr_sinr_mc(M, BETA, p=1.0, s2=1.0, tau=3, trials=20000, rng=rng)
    assert abs(a - b) / a < 0.02


def test_pilot_contamination_saturates():
    lim = contamination_limit(BETA)
    assert lim == pytest.approx(1.0 / (0.1 ** 2 + 0.05 ** 2))
    s = [uatf_mr_sinr(M, BETA, 1.0, 1.0, 3) for M in (1e2, 1e4, 1e6)]
    assert s[0] < s[1] < s[2] < lim
    assert abs(s[2] / lim - 1) < 1e-3


def test_power_can_scale_as_one_over_sqrt_M():
    E, b, s2 = 2.0, np.array([[0.5]]), 1.0
    s = [uatf_mr_sinr(M, b, E / np.sqrt(M), s2, 1) for M in (1e2, 1e4, 1e6, 1e8)]
    lim = power_scaling_limit(E, 0.5, s2, 1)
    assert all(np.diff(s) > 0)
    assert abs(s[-1] / lim - 1) < 1e-3
    # scaling as 1/M instead makes the SINR vanish with estimated CSI
    t = [uatf_mr_sinr(M, b, E / M, s2, 1) for M in (1e2, 1e4, 1e6)]
    assert t[-1] < 1e-4
