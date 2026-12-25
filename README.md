# Massive MIMO

[![checks](https://github.com/VedaMahi321/massive-mimo/actions/workflows/checks.yml/badge.svg)](https://github.com/VedaMahi321/massive-mimo/actions/workflows/checks.yml)

What happens on the uplink when a base station has many more antennas than it has users: channel hardening,
favourable propagation, the closed-form rate bounds for maximum-ratio (MR) and zero-forcing (ZF) combining, and the
pilot-contamination ceiling. Every closed form is checked against Monte Carlo from its definition, in Python
([mmimo/core.py](mmimo/core.py), [tests/test_mmimo.py](tests/test_mmimo.py)) and independently in base MATLAB
([matlab/check_mmimo.m](matlab/check_mmimo.m)).

Model: M antennas, K single-antenna users per cell, i.i.d. Rayleigh fading h ~ CN(0, beta I_M), noise variance s2,
user power p.

## Install

```
pip install git+https://github.com/VedaMahi321/massive-mimo
```

Then `import mmimo`. Tests from a clone: `pip install -e .[test]` and `python -m pytest`. MATLAB: `cd matlab; check_mmimo`.

## What is checked

| Result | Closed form | Check |
|---|---|---|
| Channel hardening | Var(\|\|h\|\|^2 / M) = 1/M | M = 16 and 128, 40,000 draws: M x variance 0.996-1.00 |
| Favourable propagation | E\|h_1^H h_2 / M\|^2 = 1/M | M x value 1.00 |
| MR, perfect CSI | R >= log2(1 + snr (M-1) / (snr (K-1) + 1)) | Monte Carlo above the bound by 0.02-0.1 bit/s/Hz in three (M, K, SNR) cases |
| ZF, perfect CSI | R >= log2(1 + snr (M-K)) | above the bound by less than 0.05 bit/s/Hz |
| ZF SINR distribution | 1/[(H^H H)^-1]_kk ~ Gamma(M-K+1, 1) | M = 40, K = 6: mean 34.98, variance 34.8 (both 35) |
| Ordering | MMSE >= ZF and MMSE >= MR | every case |
| Pilot contamination | SINR = p tau M beta_jk^2 / (D (sum beta_li + s2/p) + p tau M sum_{l!=j} beta_lk^2) | against the definition with the expectations by Monte Carlo: within 0.3% (M = 16) and 0.4% (M = 100) |
| Ceiling | SINR -> beta_jk^2 / sum_{l!=j} beta_lk^2 as M -> infinity | 80 for the example gains; M = 10^6 gives 79.97 |
| Power scaling | estimated CSI: p = E / sqrt(M) keeps SINR -> tau E^2 beta^2 / s2^2; p = E/M sends it to 0 | as stated |

## Rate against the number of antennas

![rate vs M](docs/rate_vs_M.png)

[examples/rate_vs_antennas.py](examples/rate_vs_antennas.py). Left: perfect CSI, K = 10, SNR 0 dB; the bounds are
tight once M is a few times K, and ZF meets MMSE. Right: three cells reusing one pilot; however many antennas are
added, MR stays below log2(1 + 80) = 6.3 bit/s/Hz, set only by the large-scale gains of the users that share the
pilot.

## The pilot-contamination formula

Users k of all L cells send the same pilot of length tau, so base station j receives
y = sqrt(p tau) sum_l h_lk + n and combines with v = y (the MMSE estimate of h_jk up to a scale, which cancels).
With D = p tau sum_l beta_lk + s2:

- E[v^H h_jk] = sqrt(p tau) M beta_jk,
- E\|v^H h_li\|^2 = M beta_li D for a user on another pilot,
- E\|v^H h_lk\|^2 = M beta_lk D + p tau M^2 beta_lk^2 for a user on the same pilot (the second term from
  E\|\|h\|\|^4 = (M^2 + M) beta^2),
- E\|\|v\|\|^2 = M D.

Putting these into the use-and-then-forget SINR p\|E[v^H h_jk]\|^2 / (sum p E\|v^H h_li\|^2 - p\|E[v^H h_jk]\|^2
+ s2 E\|\|v\|\|^2) gives the formula in the table; the M^2 terms leave the ceiling.

## Limits

i.i.d. Rayleigh fading only (no spatial correlation, so no pilot-contamination-free regime of Bjornson et al. 2018),
uplink only, single-antenna users, no power control. Simulation only.

## References

- T. L. Marzetta, "Noncooperative cellular wireless with unlimited numbers of base station antennas", IEEE Trans.
  Wireless Commun., 9(11), 2010.
- H. Q. Ngo, E. G. Larsson, T. L. Marzetta, "Energy and spectral efficiency of very large multiuser MIMO systems",
  IEEE Trans. Commun., 61(4), 2013.
- E. Bjornson, J. Hoydis, L. Sanguinetti, *Massive MIMO Networks*, Foundations and Trends in Signal Processing, 2017.
- E. Bjornson, J. Hoydis, L. Sanguinetti, "Massive MIMO has unlimited capacity", IEEE Trans. Wireless Commun.,
  17(1), 2018.
- T. L. Marzetta, E. G. Larsson, H. Yang, H. Q. Ngo, *Fundamentals of Massive MIMO*, Cambridge University Press, 2016.

## Licence

MIT.
