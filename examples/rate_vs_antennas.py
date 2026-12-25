"""Spectral efficiency per user against the number of antennas M: MR, ZF and
MMSE with perfect CSI (Monte Carlo, K = 10, SNR 0 dB) with the closed-form
lower bounds, and MR with pilot contamination (closed form). Saves
docs/rate_vs_M.png. Run from the repo root: python examples/rate_vs_antennas.py"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mmimo import ergodic_rates, mr_lower_bound, zf_lower_bound, uatf_mr_sinr, contamination_limit

rng = np.random.default_rng(0)
K, snr = 10, 1.0
Ms = [16, 32, 64, 128, 256]
r = [ergodic_rates(M, K, snr, 300, rng) for M in Ms]
beta = np.array([[1.0, 0.5, 0.3], [0.1, 0.2, 0.05], [0.05, 0.1, 0.2]])
Mc = np.logspace(1, 5, 60)
pc = [np.log2(1 + uatf_mr_sinr(M, beta, 1.0, 1.0, 3)) for M in Mc]

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for key, mk in (("mr", "o"), ("zf", "s"), ("mmse", "^")):
    ax[0].plot(Ms, [x[key] for x in r], mk, label=key.upper() + " (Monte Carlo)")
Mf = np.arange(12, 257)
ax[0].plot(Mf, mr_lower_bound(Mf, K, snr), "C0-", lw=1, label="MR lower bound")
ax[0].plot(Mf, zf_lower_bound(Mf, K, snr), "C1-", lw=1, label="ZF lower bound")
ax[0].set_xscale("log", base=2)
ax[0].set_xlabel("antennas M")
ax[0].set_ylabel("bit/s/Hz per user")
ax[0].set_title("Perfect CSI, K = 10, SNR 0 dB")
ax[0].legend(fontsize=8)
ax[1].semilogx(Mc, pc, label="MR, use-and-then-forget bound")
ax[1].axhline(np.log2(1 + contamination_limit(beta)), color="0.5", ls="--", label="M -> infinity limit")
ax[1].set_xlabel("antennas M")
ax[1].set_title("Three cells sharing one pilot")
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig("docs/rate_vs_M.png", dpi=130)
for M, x in zip(Ms, r):
    print(M, {k: round(v, 3) for k, v in x.items()}, round(mr_lower_bound(M, K, snr), 3), round(zf_lower_bound(M, K, snr), 3))
