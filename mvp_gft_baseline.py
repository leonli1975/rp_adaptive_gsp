"""
Graph Fourier Transform (GFT) Spectral Leakage Baseline
for Topology Change Detection

Compares with Graph LMS: GFT detects changes in the graph spectral domain.
When topology changes, the pre-change GFT basis no longer diagonalizes the signal
covariance, causing energy to "leak" into high-frequency spectral bins.

Method:
  1. Eigendecompose pre-change Laplacian: L = U Λ U^T
  2. Estimate signal bandwidth B0 from pre-change data (95% energy threshold)
  3. For each new observation y(t), compute GFT: α(t) = U^T y(t)
  4. Spectral leakage: L(t) = sum(|α_k|^2 for k >= B0) / sum(|α_k|^2)
  5. CUSUM on L(t) for detection

Reference concept: Sandryhaila & Moura (2014), "Discrete Signal Processing on Graphs"
"""

import numpy as np
import pandapower as pp
import pandapower.networks as pn
from scipy import sparse
from scipy.sparse import linalg as spla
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

from mvp_glms_topology_detection import build_graph_from_net, GraphLMS
from mvp_real_ieee123 import build_graph_from_net as build_graph_123
from ieee123_data import build_ieee123_network


# ===========================================================================
# Data Generation (works for both 33-bus and 123-bus)
# ===========================================================================

def generate_samples(net, n_samples, rng, load_std=0.2, noise_snr_db=25.0):
    """Generate noisy voltage angle samples via power flow with load variation."""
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
# GFT Spectral Leakage Detector
# ===========================================================================

class GFTSpectralDetector:
    """GFT-based topology change detection via spectral leakage monitoring.

    Precomputes the eigendecomposition of the pre-change graph Laplacian,
    then detects changes by monitoring energy leakage into high-frequency
    GFT bins.
    """

    def __init__(self, L, n_eigs=None):
        """
        Parameters
        ----------
        L : sparse matrix, shape (N, N)
            Normalized graph Laplacian of the pre-change graph.
        n_eigs : int or None
            Number of eigenvectors to compute. If None, compute all.
        """
        self.N = L.shape[0]
        self.L = L

        if n_eigs is None:
            n_eigs = self.N

        print(f"  Computing {n_eigs} eigenvectors of {self.N}x{self.N} Laplacian...")
        t0 = time.time()
        self.evals, self.evecs = spla.eigsh(L, k=n_eigs - 1, which='SM')
        # eigsh returns in increasing eigenvalue order
        # Add the zero eigenvalue eigenvector (all-ones, normalized)
        ones = np.ones(self.N) / np.sqrt(self.N)
        self.evals = np.concatenate([[0.0], self.evals])
        self.evecs = np.column_stack([ones, self.evecs])
        self.eig_time = time.time() - t0
        print(f"  Eigendecomposition: {self.eig_time:.2f}s")

        self.B0 = None  # bandwidth (estimated from pre-change data)

    def estimate_bandwidth(self, Y, energy_threshold=0.95):
        """Estimate graph bandwidth from pre-change data.

        Parameters
        ----------
        Y : ndarray, shape (T, N)
            Pre-change graph signals.
        energy_threshold : float
            Fraction of total energy to capture for bandwidth cutoff.

        Returns
        -------
        B0 : int
            Number of lowest-frequency GFT coefficients capturing
            at least energy_threshold of total energy.
        """
        # Average GFT of pre-change signals
        alpha = self.evecs.T @ Y.T  # (N, T)
        alpha_pow = np.mean(np.abs(alpha)**2, axis=1)  # (N,)

        # Cumulative energy in increasing eigenvalue order
        cum_energy = np.cumsum(alpha_pow) / np.sum(alpha_pow)
        self.B0 = int(np.searchsorted(cum_energy, energy_threshold) + 1)
        self.B0 = min(self.B0, self.N - 1)
        self.alpha_pow = alpha_pow
        print(f"  Estimated bandwidth B0 = {self.B0} "
              f"(captures {cum_energy[self.B0-1]*100:.1f}% energy)")
        return self.B0

    def compute_leakage(self, y):
        """Compute spectral leakage for a single observation.

        Parameters
        ----------
        y : ndarray, shape (N,)
            Graph signal observation.

        Returns
        -------
        leakage : float
            Fraction of total GFT energy in frequencies >= B0.
        """
        alpha = self.evecs.T @ y  # (N,)
        total_energy = np.dot(alpha, alpha)
        if total_energy < 1e-12:
            return 0.0
        hi_energy = np.dot(alpha[self.B0:], alpha[self.B0:])
        return hi_energy / total_energy


# ===========================================================================
# Comparison Pipeline
# ===========================================================================

def run_gft_lms_comparison(net_before, net_after, graph_builder,
                            T=300, t_change=150, load_std=0.2,
                            noise_snr_db=25.0, K=5, mu=0.01, seed=42,
                            n_ties=None):
    """Run both GFT spectral leakage and Graph LMS on the same dataset."""

    rng = np.random.default_rng(seed)
    train_end = int(t_change * 0.8)
    warmup = 50
    N = net_before.bus.shape[0]

    # ---- Build graph and generate data ----
    W, L = graph_builder(net_before)
    V_pre = generate_samples(net_before, t_change, rng, load_std, noise_snr_db)
    V_post = generate_samples(net_after, T - t_change, rng, load_std, noise_snr_db)
    V = np.vstack([V_pre, V_post])

    print(f"\n  Dataset: T={T}, t_change={t_change}, N={N}")
    print(f"  Signal std pre: {np.std(V_pre):.4f}, post: {np.std(V_post):.4f}")

    # ---- GFT Spectral Leakage ----
    print(f"  --- GFT Spectral Detector ---")
    t0 = time.time()
    gft = GFTSpectralDetector(L)
    B0 = gft.estimate_bandwidth(V_pre[:train_end])

    leakage = np.zeros(T)
    for t in range(T):
        leakage[t] = gft.compute_leakage(V[t])

    # CUSUM on leakage
    baseline_l = leakage[warmup:t_change]
    mu_l, sigma_l = np.mean(baseline_l), np.std(baseline_l)
    th_l = 5.0 * sigma_l
    cusum_l = np.zeros(T); S = 0.0; dt_l = None
    for t in range(T):
        S = max(0.0, S + (leakage[t] - mu_l))
        cusum_l[t] = S
        if S > th_l and dt_l is None and t >= t_change:
            dt_l = t

    pre_l = np.mean(leakage[train_end:t_change])
    post_l = np.mean(leakage[t_change:min(t_change+50, T)])
    pre_ls = np.std(leakage[train_end:t_change])
    gft_time = time.time() - t0

    # ---- Graph LMS (freeze-based) ----
    print(f"  --- Graph LMS ---")
    t0 = time.time()
    glms = GraphLMS(L, K=K, mu=mu)
    for t in range(train_end):
        glms.update(V[t])
    h_frozen = glms.h.copy()
    res_lms = np.zeros(T)
    for t in range(train_end, T):
        yh = glms.filter(V[t], h_frozen)
        res_lms[t] = float(np.dot(V[t] - yh, V[t] - yh))
    # Also compute normalized residual
    res_norm = np.zeros(T)
    for t in range(train_end, T):
        sig_pow = max(np.dot(V[t], V[t]), 1e-12)
        res_norm[t] = res_lms[t] / sig_pow

    # CUSUM on normalized LMS residual
    baseline_r = res_norm[train_end:t_change]
    mu_r, sigma_r = np.mean(baseline_r), np.std(baseline_r)
    th_r = 5.0 * sigma_r
    cusum_r = np.zeros(T); S = 0.0; dt_r = None
    for t in range(T):
        S = max(0.0, S + (res_norm[t] - mu_r))
        cusum_r[t] = S
        if S > th_r and dt_r is None and t >= t_change:
            dt_r = t

    pre_r = np.mean(res_norm[train_end:t_change])
    post_r = np.mean(res_norm[t_change:min(t_change+50, T)])
    pre_rs = np.std(res_norm[train_end:t_change])
    lms_time = time.time() - t0

    # ---- Results ----
    result = {
        "N": N, "T": T, "t_change": t_change, "B0": B0,
        "GFT": {
            "pre_mean": pre_l, "post_mean": post_l,
            "ratio": post_l / max(pre_l, 1e-12),
            "snr": (post_l - pre_l) / max(pre_ls, 1e-12),
            "detection_time": dt_l,
            "delay": dt_l - t_change if dt_l else None,
            "threshold": th_l,
            "leakage": leakage, "cusum": cusum_l,
            "time_s": gft_time,
            "eig_time": gft.eig_time,
        },
        "LMS": {
            "pre_mean": pre_r, "post_mean": post_r,
            "ratio": post_r / max(pre_r, 1e-12),
            "snr": (post_r - pre_r) / max(pre_rs, 1e-12),
            "detection_time": dt_r,
            "delay": dt_r - t_change if dt_r else None,
            "threshold": th_r,
            "residual_raw": res_lms, "residual_norm": res_norm,
            "cusum": cusum_r,
            "time_s": lms_time,
        },
    }
    return result


# ===========================================================================
# Plotting
# ===========================================================================

def plot_gft_lms_comparison(result, title, save_path):
    T = result["T"]; tc = result["t_change"]; B0 = result["B0"]
    gft = result["GFT"]; lms = result["LMS"]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # GFT leakage
    ax = axes[0, 0]
    ax.plot(gft["leakage"], "purple", linewidth=0.5, alpha=0.7)
    ax.axvline(tc, color="red", linestyle="--", linewidth=2)
    ax.axhline(gft["pre_mean"], color="purple", linestyle="--", alpha=0.5)
    ax.set_xlabel("Sample t"); ax.set_ylabel("Leakage fraction")
    ax.set_title(f"GFT: Spectral Leakage (B0={B0})"); ax.grid(alpha=0.3)

    # GFT CUSUM
    ax = axes[0, 1]
    ax.plot(gft["cusum"], "purple", linewidth=1.0)
    ax.axhline(gft["threshold"], color="red", linestyle="--", linewidth=1.5,
               label=f"Th={gft['threshold']:.3f}")
    ax.axvline(tc, color="red", linestyle=":", linewidth=1.5)
    if gft["detection_time"]:
        ax.axvline(gft["detection_time"], color="orange", linestyle="--",
                   linewidth=1.5, label=f"Det t={gft['detection_time']}")
    ax.set_xlabel("Sample t")
    ax.set_title(f"GFT CUSUM (delay={gft['delay']} samples)")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)

    # LMS normalized residual
    ax = axes[0, 2]
    ax.plot(lms["residual_norm"], "b-", linewidth=0.5, alpha=0.7)
    ax.axvline(tc, color="red", linestyle="--", linewidth=2)
    ax.set_xlabel("Sample t"); ax.set_ylabel(r"$\|e\|^2/\|y\|^2$")
    ax.set_title("Graph LMS: Normalized Residual"); ax.grid(alpha=0.3)

    # GFT spectrum at key timesteps
    ax = axes[1, 0]
    N = result["N"]
    # (spectrum data is stored separately, skip for now)
    ax.text(0.5, 0.5, f"GFT eigenspectrum\nB0={B0}/{N} components",
            transform=ax.transAxes, ha='center', va='center', fontsize=12)
    ax.set_title("Graph Frequency Spectrum"); ax.axis("off")

    # LMS CUSUM
    ax = axes[1, 1]
    ax.plot(lms["cusum"], "b-", linewidth=1.0)
    ax.axhline(lms["threshold"], color="red", linestyle="--", linewidth=1.5,
               label=f"Th={lms['threshold']:.4f}")
    ax.axvline(tc, color="red", linestyle=":", linewidth=1.5)
    if lms["detection_time"]:
        ax.axvline(lms["detection_time"], color="orange", linestyle="--",
                   linewidth=1.5, label=f"Det t={lms['detection_time']}")
    ax.set_xlabel("Sample t")
    ax.set_title(f"LMS CUSUM (delay={lms['delay']} samples)")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)

    # Summary table
    ax = axes[1, 2]; ax.axis("off")
    lines = [
        f"GFT vs LMS Comparison — {title}",
        "",
        f"N={result['N']}, K=5, μ=0.01",
        f"GFT bandwidth: B0={B0}",
        "",
        f"{'Metric':>18s}  {'GFT':>10s}  {'LMS':>10s}",
        f"{'─'*18}  {'─'*10}  {'─'*10}",
        f"{'Pre-change μ':>18s}  {gft['pre_mean']:>10.5f}  {lms['pre_mean']:>10.5f}",
        f"{'Post-change μ':>18s}  {gft['post_mean']:>10.5f}  {lms['post_mean']:>10.5f}",
        f"{'Ratio':>18s}  {gft['ratio']:>10.2f}x  {lms['ratio']:>10.2f}x",
        f"{'Detection SNR':>18s}  {gft['snr']:>10.2f}σ  {lms['snr']:>10.2f}σ",
        f"{'Detection delay':>18s}  {str(gft['delay']):>10s}  {str(lms['delay']):>10s}",
        f"{'Compute time':>18s}  {gft['time_s']:>9.3f}s  {lms['time_s']:>9.3f}s",
        f"{'Eigendecomp':>18s}  {gft['eig_time']:>9.3f}s  {'N/A':>10s}",
        f"{'Per-sample':>18s}  {gft['time_s']/T*1000-gft['eig_time']/T*1000:>9.3f}ms  "
        f"{lms['time_s']/T*1000:>9.3f}ms",
        "",
        "GFT: O(N³) eigendecomp + O(N²)/sample",
        "LMS: O(KN)/sample (node-domain)",
    ]
    ax.text(0.02, 0.98, "\n".join(lines), transform=ax.transAxes,
            fontsize=7.5, verticalalignment="top", fontfamily="monospace")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.savefig(save_path.replace(".png", ".svg"), bbox_inches="tight")
    print(f"  Figure saved to {save_path}")


# ===========================================================================
# Main
# ===========================================================================

def main():
    print("=" * 60)
    print("GFT Spectral Leakage vs Graph LMS — Comparison")
    print("=" * 60)

    # ---- System 1: IEEE 33-bus ----
    print("\n[1/2] IEEE 33-bus...")
    net1_33 = pn.case33bw(); pp.runpp(net1_33, numba=False)
    net2_33 = pn.case33bw()
    oi = net2_33.line.index[net2_33.line["in_service"] == False].tolist()
    for idx in oi[:5]:
        net2_33.line.at[idx, "in_service"] = True
    pp.runpp(net2_33, numba=False)

    r_33 = run_gft_lms_comparison(
        net1_33, net2_33, build_graph_from_net,
        T=300, t_change=150, load_std=0.2, noise_snr_db=25,
        K=5, mu=0.01, seed=42)

    print(f"\n  {'':>18s}  {'GFT Leakage':>12s}  {'LMS Norm Res':>14s}")
    print(f"  {'Pre-change μ':>18s}  {r_33['GFT']['pre_mean']:>12.5f}  "
          f"{r_33['LMS']['pre_mean']:>14.5f}")
    print(f"  {'Post-change μ':>18s}  {r_33['GFT']['post_mean']:>12.5f}  "
          f"{r_33['LMS']['post_mean']:>14.5f}")
    print(f"  {'Ratio':>18s}  {r_33['GFT']['ratio']:>11.2f}x  "
          f"{r_33['LMS']['ratio']:>13.2f}x")
    print(f"  {'SNR':>18s}  {r_33['GFT']['snr']:>11.2f}σ  "
          f"{r_33['LMS']['snr']:>13.2f}σ")
    print(f"  {'Delay':>18s}  {str(r_33['GFT']['delay']):>12s}  "
          f"{str(r_33['LMS']['delay']):>14s}")

    plot_gft_lms_comparison(r_33, "IEEE 33-bus", "mvp_gft_vs_lms_33bus.png")

    # ---- System 2: Real IEEE 123-bus ----
    print("\n[2/2] Real IEEE 123-bus...")
    net1_123, net2_123, _, _ = build_ieee123_network()

    r_123 = run_gft_lms_comparison(
        net1_123, net2_123, build_graph_123,
        T=300, t_change=150, load_std=0.1, noise_snr_db=30,
        K=5, mu=0.01, seed=42)

    print(f"\n  {'':>18s}  {'GFT Leakage':>12s}  {'LMS Norm Res':>14s}")
    print(f"  {'Pre-change μ':>18s}  {r_123['GFT']['pre_mean']:>12.5f}  "
          f"{r_123['LMS']['pre_mean']:>14.5f}")
    print(f"  {'Post-change μ':>18s}  {r_123['GFT']['post_mean']:>12.5f}  "
          f"{r_123['LMS']['post_mean']:>14.5f}")
    print(f"  {'Ratio':>18s}  {r_123['GFT']['ratio']:>11.2f}x  "
          f"{r_123['LMS']['ratio']:>13.2f}x")
    print(f"  {'SNR':>18s}  {r_123['GFT']['snr']:>11.2f}σ  "
          f"{r_123['LMS']['snr']:>13.2f}σ")
    print(f"  {'Delay':>18s}  {str(r_123['GFT']['delay']):>12s}  "
          f"{str(r_123['LMS']['delay']):>14s}")

    plot_gft_lms_comparison(r_123, "Real IEEE 123-bus", "mvp_gft_vs_lms_123bus.png")

    print("\n" + "=" * 60)
    print("Comparison complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()
