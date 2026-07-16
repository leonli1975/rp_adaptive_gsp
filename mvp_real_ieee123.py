"""
Online Graph LMS Topology Change Detection on Real IEEE 123-Bus Test Feeder

Uses the constructed IEEE 123 bus network with realistic line impedances (ACSR conductors)
and radial topology with tie switches. Tests both freeze-based and online drift-based detection.

Key differences from synthetic 123-bus:
  - Real ACSR conductor impedances (1/0, 2/0, 4/0, 336.4 kcmil)
  - Radial tree topology with laterals and sub-laterals
  - Realistic load distribution (spot + distributed)
  - Multiple tie switches for topology variation
"""

import numpy as np
import pandapower as pp
from scipy import sparse
from copy import deepcopy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    'font.size': 8,
    'axes.titlesize': 8,
    'axes.labelsize': 8,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 8,
    'figure.titlesize': 8
})

import time

from ieee123_data import build_ieee123_network


# ===========================================================================
# 1. Graph Construction
# ===========================================================================

def build_graph_from_net(net):
    """Build normalized Laplacian from pandapower network.
    Bus indices in pandapower are 1-based; convert to 0-based for sparse matrix.
    """
    ins = net.line[net.line["in_service"] == True]
    N = net.bus.shape[0]
    R = ins["r_ohm_per_km"].values * ins["length_km"].values
    X = ins["x_ohm_per_km"].values * ins["length_km"].values
    Y_mag = 1.0 / np.sqrt(R**2 + X**2)
    row, col, data = [], [], []
    for idx, (_, l) in enumerate(ins.iterrows()):
        u, v = int(l["from_bus"]) - 1, int(l["to_bus"]) - 1   # 1-based → 0-based
        w = Y_mag[idx]
        row.extend([u, v]); col.extend([v, u]); data.extend([w, w])
    W = sparse.csr_matrix((data, (row, col)), shape=(N, N))
    deg = np.array(W.sum(axis=1)).flatten()
    dis = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0)
    L = sparse.eye(N) - sparse.diags(dis) @ W @ sparse.diags(dis)
    return W, L


# ===========================================================================
# 2. Data Generation
# ===========================================================================

def generate_samples(net, n_samples, rng, load_std=0.1, noise_snr_db=30.0):
    base_p = net.load["p_mw"].values.copy()
    base_q = net.load["q_mvar"].values.copy()
    N = net.bus.shape[0]
    ns0 = deepcopy(net); pp.runpp(ns0, numba=False)
    sig_pow = np.mean(ns0.res_bus["va_degree"].values ** 2)
    noise_std = np.sqrt(max(sig_pow, 1e-8) / (10 ** (noise_snr_db / 10)))
    V = np.zeros((n_samples, N))
    for i in range(n_samples):
        ns = deepcopy(net)
        scale = 1.0 + rng.normal(0, load_std, len(base_p))
        ns.load["p_mw"] = base_p * np.maximum(scale, 0.05)
        ns.load["q_mvar"] = base_q * np.maximum(scale, 0.05)
        pp.runpp(ns, numba=False)
        V[i] = ns.res_bus["va_degree"].values + rng.normal(0, noise_std, N)
    V -= V.mean(axis=1, keepdims=True)
    return V


# ===========================================================================
# 3. Graph LMS (per-node, normalized)
# ===========================================================================

class GraphLMS:
    def __init__(self, L, K=5, mu=0.01):
        self.N = L.shape[0]; self.K = K; self.mu = mu
        self.S = sparse.eye(self.N, format="csr") - L
        self.h = np.zeros((K, self.N))
        self._Sp = [sparse.eye(self.N, format="csr")]
        for _ in range(1, K):
            self._Sp.append(self._Sp[-1] @ self.S)

    def filter(self, y, h=None):
        if h is None: h = self.h
        yh = np.zeros(self.N)
        for k in range(1, self.K):
            yh += h[k] * (self._Sp[k] @ y)
        return yh

    def update(self, y):
        shifted = []; ip = np.zeros(self.N)
        for k in range(1, self.K):
            sk = self._Sp[k] @ y; shifted.append(sk); ip += sk ** 2
        ip = 1e-4 + ip / max(self.K - 1, 1)
        yh = np.zeros(self.N)
        for ki, k in enumerate(range(1, self.K)):
            yh += self.h[k] * shifted[ki]
        e = y - yh
        step = self.mu / ip
        for ki, k in enumerate(range(1, self.K)):
            self.h[k] += step * e * shifted[ki]
        return yh, float(np.dot(e, e))


# ===========================================================================
# 4. Detection Functions
# ===========================================================================

def online_detect(V, L, t_change, K=5, mu=0.01, warmup=50, cusum_k=5.0):
    T = len(V)
    glms = GraphLMS(L, K=K, mu=mu)
    residuals = np.zeros(T)
    drift = np.zeros(T)
    h_prev = glms.h.copy()
    for t in range(T):
        _, residuals[t] = glms.update(V[t])
        drift[t] = np.sum((glms.h - h_prev) ** 2)
        h_prev = glms.h.copy()
    baseline = drift[warmup:t_change]
    mu0, sigma0 = np.mean(baseline), np.std(baseline)
    threshold = cusum_k * sigma0
    cusum = np.zeros(T); S = 0.0; dt = None
    for t in range(T):
        S = max(0.0, S + (drift[t] - mu0))
        cusum[t] = S
        if S > threshold and dt is None and t >= t_change:
            dt = t
    return dt, drift, residuals, cusum, threshold, mu0, sigma0


def freeze_detect(V, L, t_change, train_end, K=5, mu=0.01, cusum_k=5.0):
    """Freeze-based detection using NORMALIZED residuals."""
    T = len(V)
    glms = GraphLMS(L, K=K, mu=mu)
    residuals_raw = np.zeros(T)
    residuals_norm = np.zeros(T)
    for t in range(train_end):
        _, residuals_raw[t] = glms.update(V[t])
    h_frozen = glms.h.copy()
    for t in range(train_end, T):
        yh = glms.filter(V[t], h_frozen)
        e2 = float(np.dot(V[t] - yh, V[t] - yh))
        residuals_raw[t] = e2
        sig_pow = max(np.dot(V[t], V[t]), 1e-12)
        residuals_norm[t] = e2 / sig_pow

    # CUSUM on normalized residuals
    baseline = residuals_norm[train_end:t_change]
    mu0, sigma0 = np.mean(baseline), np.std(baseline)
    threshold = cusum_k * sigma0
    cusum = np.zeros(T); S = 0.0; dt = None
    for t in range(T):
        S = max(0.0, S + (residuals_norm[t] - mu0))
        cusum[t] = S
        if S > threshold and dt is None and t >= t_change:
            dt = t
    return dt, residuals_raw, residuals_norm, cusum, threshold


# ===========================================================================
# 5. Main Pipeline
# ===========================================================================

def main():
    print("=" * 60)
    print("IEEE 123-Bus Real Feeder — Online Topology Detection")
    print("=" * 60)

    T, t_change = 300, 150
    K, mu, seed = 5, 0.01, 42
    warmup, train_end = 50, int(t_change * 0.8)

    # ---- Build networks ----
    print("\n[1/3] Building IEEE 123 bus network...")
    net_before, net_after, tie_indices, Zbase = build_ieee123_network()
    N = net_before.bus.shape[0]
    n_ties = len(tie_indices)
    print(f"  Buses: {N}, Radial lines: {(net_before.line['in_service']==True).sum()}")
    print(f"  Tie switches: {n_ties}")

    # Build graph from radial topology
    _, L = build_graph_from_net(net_before)
    print(f"  Graph edges: {L.nnz - N} (non-zero off-diagonals)")

    # ---- Generate data ----
    print(f"\n[2/3] Generating data (T={T}, t_change={t_change}, load_std=0.1, SNR=30dB)...")
    rng = np.random.default_rng(seed)
    t0 = time.time()
    V_pre = generate_samples(net_before, t_change, rng, load_std=0.1, noise_snr_db=30)
    V_post = generate_samples(net_after, T - t_change, rng, load_std=0.1, noise_snr_db=30)
    V = np.vstack([V_pre, V_post])
    gen_time = time.time() - t0
    print(f"  Data generation: {gen_time:.1f}s ({T} power flows)")

    signal_pow = np.mean(V ** 2)
    noise_pow = np.mean((V - np.roll(V, 1, axis=0))**2)  # rough estimate
    print(f"  Signal power: {signal_pow:.4f}, temporal variation: {noise_pow:.6f}")

    # ---- Online detection ----
    print(f"\n[3/3] Running detection (K={K}, μ={mu})...")
    t0 = time.time()
    dt_on, drift, res_on, cusum_on, th_on, mu_d, sig_d = \
        online_detect(V, L, t_change, K=K, mu=mu, warmup=warmup, cusum_k=5.0)
    t_on = time.time() - t0

    t0 = time.time()
    dt_fz, res_fz_raw, res_fz_norm, cusum_fz, th_fz = \
        freeze_detect(V, L, t_change, train_end, K=K, mu=mu, cusum_k=5.0)
    t_fz = time.time() - t0

    # ---- Results ----
    dr_pre = np.mean(drift[warmup:t_change])
    dr_post = np.mean(drift[t_change:t_change+50])
    dr_ratio = dr_post / max(dr_pre, 1e-12)
    dr_snr = (dr_post - dr_pre) / max(np.std(drift[warmup:t_change]), 1e-12)

    fz_pre = np.mean(res_fz_norm[train_end:t_change])
    fz_post = np.mean(res_fz_norm[t_change:t_change+50])
    fz_ratio = fz_post / max(fz_pre, 1e-12)
    fz_snr = (fz_post - fz_pre) / max(np.std(res_fz_norm[train_end:t_change]), 1e-12)

    # Also compute raw residual metrics for comparison
    fz_raw_pre = np.mean(res_fz_raw[train_end:t_change])
    fz_raw_post = np.mean(res_fz_raw[t_change:t_change+50])
    fz_raw_ratio = fz_raw_post / max(fz_raw_pre, 1e-12)

    # Signal power change
    sig_pow = np.sum(V**2, axis=1)
    sig_pre = np.mean(sig_pow[train_end:t_change])
    sig_post = np.mean(sig_pow[t_change:t_change+50])

    print(f"\n{'':>30s}  {'Online (drift)':>16s}  {'Freeze (norm res)':>18s}")
    print(f"  {'Pre-change μ':>28s}  {dr_pre:>16.6f}  {fz_pre:>18.6f}")
    print(f"  {'Post-change μ':>28s}  {dr_post:>16.6f}  {fz_post:>18.6f}")
    print(f"  {'Ratio (post/pre)':>28s}  {dr_ratio:>15.2f}x  {fz_ratio:>17.2f}x")
    print(f"  {'Detection SNR':>28s}  {dr_snr:>15.2f}σ  {fz_snr:>17.2f}σ")
    print(f"  {'Detection delay':>28s}  {str(dt_on - t_change if dt_on else '--'):>16s}  "
          f"{str(dt_fz - t_change if dt_fz else '--'):>18s}")
    print(f"  {'Compute time':>28s}  {t_on:>15.3f}s  {t_fz:>17.3f}s")
    print(f"  {'Per-sample time':>28s}  {t_on/T*1000:>14.2f}ms  {t_fz/T*1000:>16.2f}ms")
    print(f"\n  Signal power change: {sig_pre:.1f} → {sig_post:.1f} ({sig_post/sig_pre:.3f}x)")
    print(f"  Raw residual change: {fz_raw_pre:.4f} → {fz_raw_post:.4f} ({fz_raw_ratio:.2f}x)")
    print(f"  Normalized residual: {fz_pre:.4f} → {fz_post:.4f} ({fz_ratio:.2f}x)")

    # ---- μ sweep for online + freeze normalized ----
    print(f"\n  Parameter sweeps:")
    print(f"  {'μ':>8s}  {'drift rat':>10s}  {'drift SNR':>10s}  "
          f"{'norm rat':>10s}  {'norm SNR':>10s}  {'delay':>8s}")
    for mu_val in [0.005, 0.01, 0.02, 0.05]:
        dt, dft, _, _, _, _, _ = online_detect(V, L, t_change, K=K, mu=mu_val,
                                                  warmup=warmup, cusum_k=5.0)
        _, _, res_n, _, _ = freeze_detect(V, L, t_change, train_end, K=K, mu=mu_val, cusum_k=5.0)
        dpre = np.mean(dft[warmup:t_change]); dpost = np.mean(dft[t_change:t_change+50])
        drat = dpost / max(dpre, 1e-12)
        dsnr = (dpost - dpre) / max(np.std(dft[warmup:t_change]), 1e-12)
        npre = np.mean(res_n[train_end:t_change]); npost = np.mean(res_n[t_change:t_change+50])
        nrat = npost / max(npre, 1e-12)
        nsnr = (npost - npre) / max(np.std(res_n[train_end:t_change]), 1e-12)
        dl = dt - t_change if dt else "--"
        print(f"  {mu_val:>8.3f}  {drat:>10.2f}x  {dsnr:>10.2f}σ  "
              f"{nrat:>10.2f}x  {nsnr:>10.2f}σ  {str(dl):>8s}")

    # ---- Plot ----
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    ax = axes[0, 0]
    ax.plot(drift, "b-", linewidth=0.5, alpha=0.7)
    ax.axvline(t_change, color="red", linestyle="--", linewidth=2)
    ax.axhline(dr_pre, color="blue", linestyle="--", alpha=0.5)
    ax.set_xlabel("Sample t"); ax.set_ylabel(r"$\|\Delta h(t)\|^2_F$")
    ax.set_title(f"Online: Coefficient Drift (IEEE 123, SNR=30dB)"); ax.grid(alpha=0.3)

    ax = axes[0, 1]
    ax.plot(cusum_on, "g-", linewidth=1.0)
    ax.axhline(th_on, color="red", linestyle="--", linewidth=1.5)
    ax.axvline(t_change, color="red", linestyle=":", linewidth=1.5)
    if dt_on:
        ax.axvline(dt_on, color="orange", linestyle="--", linewidth=1.5)
        ax.set_title(f"Online CUSUM (delay={dt_on - t_change})")
    else:
        ax.set_title("Online CUSUM on drift")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)

    ax = axes[0, 2]
    ax.plot(res_on, "b-", linewidth=0.5, alpha=0.7)
    ax.axvline(t_change, color="red", linestyle="--", linewidth=2)
    ax.set_xlabel("Sample t"); ax.set_ylabel(r"$\|e\|^2$")
    ax.set_title("Online: LMS Residual (continuous)"); ax.grid(alpha=0.3)

    ax = axes[1, 0]
    ax.plot(res_fz_norm, "r-", linewidth=0.5, alpha=0.7)
    ax.axvline(t_change, color="red", linestyle="--", linewidth=2)
    ax.axvline(train_end, color="green", linestyle=":", linewidth=1.5, label=f"Freeze t={train_end}")
    ax.set_xlabel("Sample t"); ax.set_ylabel(r"$\|e\|^2 / \|y\|^2$")
    ax.set_title("Freeze: Normalized Residual"); ax.legend(fontsize=7); ax.grid(alpha=0.3)

    ax = axes[1, 1]
    ax.plot(cusum_fz, "r-", linewidth=1.0)
    ax.axhline(th_fz, color="red", linestyle="--", linewidth=1.5)
    ax.axvline(t_change, color="red", linestyle=":", linewidth=1.5)
    if dt_fz:
        ax.axvline(dt_fz, color="orange", linestyle="--", linewidth=1.5,
                   label=f"Detect t={dt_fz}")
    ax.set_xlabel("Sample t")
    ax.set_title(f"Freeze CUSUM (delay={dt_fz - t_change if dt_fz else '--'})")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)

    ax = axes[1, 2]; ax.axis("off")
    lines = [
        "IEEE 123-Bus Real Feeder — Topology Detection",
        "",
        f"Buses: {N}, Lines: {(net_before.line['in_service']==True).sum()}",
        f"Tie switches closed: {n_ties}",
        f"K={K}, μ={mu}, SNR=30dB, load_std=0.1",
        "",
        "Key: normalized residual = ||e||² / ||y||²",
        "(accounts for 15x signal power drop post-change)",
        "",
        f"{'Metric':>25s}  {'Online':>10s}  {'Freeze':>10s}",
        f"{'─'*25}  {'─'*10}  {'─'*10}",
        f"{'Pre-change μ':>25s}  {dr_pre:>10.6f}  {fz_pre:>10.6f}",
        f"{'Post-change μ':>25s}  {dr_post:>10.6f}  {fz_post:>10.6f}",
        f"{'Ratio (post/pre)':>25s}  {dr_ratio:>10.2f}x  {fz_ratio:>10.2f}x",
        f"{'Detection SNR':>25s}  {dr_snr:>10.2f}σ  {fz_snr:>10.2f}σ",
        f"{'Detection delay':>25s}  {str(dt_on - t_change if dt_on else '--'):>10s}  "
        f"{str(dt_fz - t_change if dt_fz else '--'):>10s}",
    ]
    ax.text(0.05, 0.95, "\n".join(lines), transform=ax.transAxes,
            fontsize=7.5, verticalalignment="top", fontfamily="monospace")

    plt.tight_layout()
    plt.savefig("mvp_real123_results.svg", dpi=150, bbox_inches="tight")
    plt.savefig("mvp_real123_results.png", dpi=150, bbox_inches="tight")
    print(f"\nFigure saved to mvp_real123_results.png")
    print("=" * 60)


if __name__ == "__main__":
    main()
