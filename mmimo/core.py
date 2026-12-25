"""Massive MIMO uplink from first principles. NumPy only.

M base-station antennas, K single-antenna users per cell, i.i.d. Rayleigh
fading h ~ CN(0, beta I_M). References: T. L. Marzetta, "Noncooperative
cellular wireless with unlimited numbers of base station antennas", IEEE
Trans. Wireless Commun. 9(11), 2010; H. Q. Ngo, E. G. Larsson, T. L. Marzetta,
"Energy and spectral efficiency of very large multiuser MIMO systems", IEEE
Trans. Commun. 61(4), 2013; E. Bjornson, J. Hoydis, L. Sanguinetti, "Massive
MIMO Networks", Foundations and Trends in Signal Processing, 2017.
"""
import numpy as np


def crandn(rng, *shape):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)


# ---------------------------------------------------------------- hardening and favourable propagation

def hardening_stats(M, trials, rng):
    """Mean and variance of ||h||^2 / M for h ~ CN(0, I_M): exactly 1 and 1/M."""
    h = crandn(rng, trials, M)
    g = np.sum(np.abs(h) ** 2, axis=1) / M
    return g.mean(), g.var()


def favourable_stats(M, trials, rng):
    """E |h_1^H h_2 / M|^2 for independent CN(0, I) vectors: exactly 1/M."""
    a = crandn(rng, trials, M)
    b = crandn(rng, trials, M)
    c = np.sum(np.conj(a) * b, axis=1) / M
    return np.mean(np.abs(c) ** 2)


# ---------------------------------------------------------------- single cell, perfect CSI

def ergodic_rates(M, K, snr, trials, rng):
    """Monte Carlo ergodic sum rate per user [bit/s/Hz] for MR, ZF and MMSE
    combining with perfect CSI, unit-power users, noise variance 1/snr."""
    out = {"mr": 0.0, "zf": 0.0, "mmse": 0.0}
    s2 = 1.0 / snr
    for _ in range(trials):
        H = crandn(rng, M, K)
        G = H.conj().T @ H
        # MR
        num = np.abs(np.diag(G)) ** 2
        tot = np.sum(np.abs(G) ** 2, axis=1)       # sum_i |h_k^H h_i|^2
        sinr = num / (tot - num + s2 * np.real(np.diag(G)))
        out["mr"] += np.mean(np.log2(1 + sinr))
        # ZF: SINR_k = 1 / (s2 [(H^H H)^{-1}]_kk)
        Gi = np.linalg.inv(G)
        out["zf"] += np.mean(np.log2(1 + 1.0 / (s2 * np.real(np.diag(Gi)))))
        # MMSE: SINR_k = 1 / [(I + snr H^H H)^{-1}]_kk - 1
        A = np.linalg.inv(np.eye(K) + snr * G)
        out["mmse"] += np.mean(np.log2(np.real(1.0 / np.diag(A))))
    return {k: v / trials for k, v in out.items()}


def mr_lower_bound(M, K, snr):
    """Ngo, Larsson and Marzetta 2013, perfect CSI, MR:
    R >= log2(1 + snr (M - 1) / (snr (K - 1) + 1))."""
    return np.log2(1 + snr * (M - 1) / (snr * (K - 1) + 1))


def zf_lower_bound(M, K, snr):
    """Ngo, Larsson and Marzetta 2013, perfect CSI, ZF (M > K):
    R >= log2(1 + snr (M - K))."""
    return np.log2(1 + snr * (M - K))


def zf_mean_inverse(M, K):
    """E[1 / [(H^H H)^{-1}]_kk] = M - K + 1 for i.i.d. CN(0, 1) H (the
    reciprocal is chi-square with 2(M - K + 1) dof, scaled by 1/2)."""
    return M - K + 1


# ---------------------------------------------------------------- multi-cell with pilot contamination

def uatf_mr_sinr(M, beta, p, s2, tau, j=0, k=0):
    """Use-and-then-forget SINR of user k in cell j with MR combining built from
    the received pilot (MMSE estimate up to scale). beta[l, i] = large-scale
    gain from user i of cell l to base station j; user k of every cell shares
    one pilot of length tau.

    SINR = p tau M beta_jk^2 / ( D (sum_{l,i} beta_li + s2/p)
                                 + p tau M sum_{l != j} beta_lk^2 ),
    D = p tau sum_l beta_lk + s2. Derived in the README."""
    beta = np.asarray(beta, dtype=float)
    D = p * tau * beta[:, k].sum() + s2
    num = p * tau * M * beta[j, k] ** 2
    other = sum(beta[l, k] ** 2 for l in range(beta.shape[0]) if l != j)
    den = D * (beta.sum() + s2 / p) + p * tau * M * other
    return num / den


def uatf_mr_sinr_mc(M, beta, p, s2, tau, trials, rng, j=0, k=0):
    """The same SINR from its definition, with the expectations estimated by
    Monte Carlo: p |E[v^H h]|^2 / (sum p E|v^H h_li|^2 - p |E[v^H h]|^2
    + s2 E ||v||^2), v = received pilot signal of the shared pilot."""
    beta = np.asarray(beta, dtype=float)
    L, K = beta.shape
    Ev_h = 0.0 + 0j
    E2 = np.zeros((L, K))
    Ev2 = 0.0
    for _ in range(trials):
        Hs = np.sqrt(beta)[:, :, None] * crandn(rng, L, K, M)
        noise = crandn(rng, M) * np.sqrt(s2)
        v = np.sqrt(p * tau) * Hs[:, k, :].sum(axis=0) + noise
        Ev_h += np.vdot(v, Hs[j, k])
        E2 += np.abs(np.einsum("m,lim->li", v.conj(), Hs)) ** 2
        Ev2 += np.vdot(v, v).real
    Ev_h /= trials
    E2 /= trials
    Ev2 /= trials
    sig = p * abs(Ev_h) ** 2
    return sig / (p * E2.sum() - sig + s2 * Ev2)


def contamination_limit(beta, j=0, k=0):
    """M -> infinity limit of the MR SINR: beta_jk^2 / sum_{l != j} beta_lk^2
    (Marzetta 2010)."""
    beta = np.asarray(beta, dtype=float)
    return beta[j, k] ** 2 / sum(beta[l, k] ** 2 for l in range(beta.shape[0]) if l != j)


def power_scaling_limit(E, beta, s2, tau):
    """Single cell, estimated CSI, user power p = E / sqrt(M): the MR SINR tends
    to tau E^2 beta^2 / s2^2 for one user (Ngo, Larsson and Marzetta 2013)."""
    return tau * E * E * beta * beta / (s2 * s2)
