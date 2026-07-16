"""
Graph LMS vs Graph RLS Comparison for Topology Change Detection
IEEE 33-bus system (Baran & Wu, 1989)

Compares:
  1. Convergence speed (residual norm over time)
  2. Detection performance (post/pre residual ratio, SNR)
  3. Computation time
  4. Robustness to forgetting factor (RLS) and step size (LMS)

Reference:
  Di Lorenzo et al. (2016) — Adaptive LMS for Graph Signals. IEEE TSIPN.
  Di Lorenzo et al. (2018) — Adaptive GSP: Algorithms and Sampling. IEEE TSP.
"""

import numpy as np
import pandapower as pp
import pandapower.networks as pn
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

from scipy import sparse
from copy import deepcopy
from typing import Tuple
import time

# ===========================================================================
# 1. Graph Construction (reuse from MVP)
# ===========================================================================

def build_graph_from_net(net):
    ins = net.line[net.line["in_service"] == True]
    N = net.bus.shape[0]
    R = ins["r_ohm_per_km"].values * ins["length_km"].values
    X = ins["x_ohm_per_km"].values * ins["length_km"].values
    Y_mag = 1.0 / np.sqrt(R**2 + X**2)
    row, col, data = [], [], []
    for i, (_, l) in enumerate(ins.iterrows()):
        u, v = int(l["from_bus"]), int(l["to_bus"])
        w = Y_mag[i]
        row.extend([u, v]); col.extend([v, u]); data.extend([w, w])
    W = sparse.csr_matrix((data, (row, col)), shape=(N, N))
    deg = np.array(W.sum(axis=1)).flatten()
    dis = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0)
    L = sparse.eye(N) - sparse.diags(dis) @ W @ sparse.diags(dis)
    return W, L


# ===========================================================================
# 2. Data Generation
# ===========================================================================

def generate_samples(net, n_samples, rng, load_std=0.2, noise_snr_db=25.0):
    base_p = net.load["p_mw"].values.copy()
    base_q = net.load["q_mvar"].values.copy()
    N = net.bus.shape[0]
    ns0 = deepcopy(net); pp.runpp(ns0, numba=False)
    sig_pow = np.mean(ns0.res_bus["va_degree"].values ** 2)
    noise_std = np.sqrt(sig_pow / (10 ** (noise_snr_db / 10)))
    V = np.zeros((n_samples, N))
    for i in range(n_samples):
        ns = deepcopy(net)
        scale = 1.0 + rng.normal(0, load_std, len(base_p))
        ns.load["p_mw"] = base_p * np.maximum(scale, 0.1)
        ns.load["q_mvar"] = base_q * np.maximum(scale, 0.1)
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
        self.h = np.zeros((K, self.N))  # h[0,:]=0 frozen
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
# 4. Graph RLS (per-node, exponentially weighted)
# ===========================================================================

class GraphRLS:
    """Per-node Graph RLS adaptive filter.

    Each node i maintains:
      - K-1 tap coefficients h_i (no h[0] — direct passthrough frozen at 0)
      - (K-1)×(K-1) inverse correlation matrix P_i

    RLS update (per node i, omitting node subscript for clarity):
      u = [(S^1 y)_i, ..., (S^{K-1} y)_i]^T   — tap inputs
      π = P·u                                   — gain vector (intermediate)
      γ = 1 / (λ + u^T·π)                       — scalar
      k = γ·π                                    — Kalman gain
      e = y_i - h^T·u                            — a priori error
      h ← h + k·e                                — coefficient update
      P ← λ^{-1}·(P - k·π^T)                    — inverse correlation update

    Parameters
    ----------
    L : normalized Laplacian
    K : filter order (total taps, h[0] frozen at 0)
    lam : forgetting factor (0 < λ ≤ 1). λ=1: no forgetting.
    delta : initial regularization (P_0 = δ^{-1} I)
    """

    def __init__(self, L, K=5, lam=0.995, delta=100.0):
        self.N = L.shape[0]
        self.K = K
        self.K_active = K - 1   # adapted taps (excl h[0])
        self.lam = lam
        self.delta = delta

        self.S = sparse.eye(self.N, format="csr") - L
        self._Sp = [sparse.eye(self.N, format="csr")]
        for _ in range(1, K):
            self._Sp.append(self._Sp[-1] @ self.S)

        # Per-node coefficients: (K, N), h[0,:]=0
        self.h = np.zeros((K, self.N))

        # Per-node inverse correlation matrices: (K_active, K_active, N)
        Pinv = 1.0 / delta  # scalar
        self.P = np.zeros((self.K_active, self.K_active, self.N))
        for i in range(self.N):
            self.P[:, :, i] = Pinv * np.eye(self.K_active)

    def filter(self, y, h=None):
        if h is None: h = self.h
        yh = np.zeros(self.N)
        for k in range(1, self.K):
            yh += h[k] * (self._Sp[k] @ y)
        return yh

    def update(self, y):
        # Pre-compute all shifted inputs: shape (K_active, N)
        U = np.zeros((self.K_active, self.N))
        for k in range(1, self.K):
            U[k-1] = self._Sp[k] @ y

        # A priori estimate: y_hat[i] = h_i^T @ u_i
        # h[1:] is (K_active, N), U is (K_active, N)
        y_hat = np.sum(self.h[1:] * U, axis=0)  # (N,)
        e_vec = y - y_hat                        # (N,)

        # ----- Vectorized RLS update -----
        # π = P_i @ u_i  for all i:  (K_active, N)
        pi = np.einsum("kli,li->ki", self.P, U)

        # γ_i = 1 / (λ + u_i^T @ π_i)
        gamma = 1.0 / (self.lam + np.sum(U * pi, axis=0))  # (N,)

        # Kalman gain: k_i = γ_i * π_i
        k_gain = gamma * pi  # (K_active, N)

        # Coefficient update: h_i += k_i * e_i
        self.h[1:] += k_gain * e_vec

        # P_i update: P_i = (P_i - γ_i * π_i @ π_i^T) / λ
        # π_i @ π_i^T is outer product: (K_active, K_active, N)
        pi_outer = np.einsum("ki,li->kli", pi, pi)
        self.P = (self.P - gamma * pi_outer) / self.lam

        return y_hat, float(np.dot(e_vec, e_vec))


# ===========================================================================
# 5. CUSUM Detection
# ===========================================================================

def cusum_detect(residuals, t_change, baseline_start, baseline_end, k=5.0):
    baseline = residuals[baseline_start:baseline_end]
    mu0, sigma0 = np.mean(baseline), np.std(baseline)
    threshold = k * sigma0
    cusum = np.zeros(len(residuals))
    S = 0.0; dt = None
    for t in range(len(residuals)):
        S = max(0.0, S + (residuals[t] - mu0))
        cusum[t] = S
        if S > threshold and dt is None and t >= t_change:
            dt = t
    return dt, cusum, threshold, mu0, sigma0


# ===========================================================================
# 6. Comparison Pipeline
# ===========================================================================

def run_comparison(T=300, t_change=150, n_ties=5, load_std=0.2,
                   noise_snr_db=25.0, K=5, mu_lms=0.01, lam_rls=0.995, seed=42):
    """Run both LMS and RLS on the same dataset and compare."""
    rng = np.random.default_rng(seed)
    train_end = int(t_change * 0.8)

    # ---- Build networks ----
    net_before = pn.case33bw(); pp.runpp(net_before, numba=False)
    _, L = build_graph_from_net(net_before)

    net_after = pn.case33bw()
    open_idx = net_after.line.index[net_after.line["in_service"] == False].tolist()
    for idx in open_idx[:n_ties]:
        net_after.line.at[idx, "in_service"] = True
    pp.runpp(net_after, numba=False)

    N = net_before.bus.shape[0]

    # ---- Generate data ----
    print("  Generating data...")
    V_pre = generate_samples(net_before, t_change, rng, load_std, noise_snr_db)
    V_post = generate_samples(net_after, T - t_change, rng, load_std, noise_snr_db)
    V = np.vstack([V_pre, V_post])

    # ---- LMS ----
    print("  Running LMS...")
    t0 = time.time()
    lms = GraphLMS(L, K=K, mu=mu_lms)
    res_lms = np.zeros(T)
    for t in range(train_end):
        _, res_lms[t] = lms.update(V[t])
    h_lms = lms.h.copy()
    for t in range(train_end, T):
        yh = lms.filter(V[t], h_lms)
        res_lms[t] = float(np.dot(V[t] - yh, V[t] - yh))
    t_lms = time.time() - t0

    # ---- RLS ----
    print("  Running RLS...")
    t0 = time.time()
    rls = GraphRLS(L, K=K, lam=lam_rls)
    res_rls = np.zeros(T)
    for t in range(train_end):
        _, res_rls[t] = rls.update(V[t])
    h_rls = rls.h.copy()
    for t in range(train_end, T):
        yh = rls.filter(V[t], h_rls)
        res_rls[t] = float(np.dot(V[t] - yh, V[t] - yh))
    t_rls = time.time() - t0

    # ---- Detection ----
    dt_lms, cusum_lms, th_lms, mu0_l, s0_l = \
        cusum_detect(res_lms, t_change, train_end, t_change, k=5.0)
    dt_rls, cusum_rls, th_rls, mu0_r, s0_r = \
        cusum_detect(res_rls, t_change, train_end, t_change, k=5.0)

    # ---- Metrics ----
    def metrics(res, name):
        pre = res[train_end:t_change]
        post = res[t_change:min(t_change+100, T)]
        pre_m, pre_s = np.mean(pre), np.std(pre)
        post_m, post_s = np.mean(post), np.std(post)
        return {
            "name": name,
            "pre_mean": pre_m, "pre_std": pre_s,
            "post_mean": post_m, "post_std": post_s,
            "ratio": post_m / max(pre_m, 1e-12),
            "snr": (post_m - pre_m) / max(pre_s, 1e-12),
            "convergence_residual": np.mean(res[train_end-20:train_end]),
            "time_s": 0,
        }

    m_lms = metrics(res_lms, "LMS"); m_lms["time_s"] = t_lms
    m_rls = metrics(res_rls, "RLS"); m_rls["time_s"] = t_rls

    result = {
        "N": N, "T": T, "t_change": t_change, "train_end": train_end,
        "K": K, "mu_lms": mu_lms, "lam_rls": lam_rls,
        "n_ties": n_ties, "load_std": load_std, "snr_db": noise_snr_db,
        "LMS": m_lms, "RLS": m_rls,
        "dt_lms": dt_lms, "dt_rls": dt_rls,
        "th_lms": th_lms, "th_rls": th_rls,
        "residuals_lms": res_lms, "residuals_rls": res_rls,
        "cusum_lms": cusum_lms, "cusum_rls": cusum_rls,
    }
    return result


# ===========================================================================
# 7. Plotting
# ===========================================================================

def plot_comparison(result, save_path="mvp_comparison.png"):
    T = result["T"]; tc = result["t_change"]; te = result["train_end"]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # Panel 1: Residual comparison
    ax = axes[0, 0]
    ax.plot(result["residuals_lms"], "b-", linewidth=0.5, alpha=0.7, label="LMS")
    ax.plot(result["residuals_rls"], "r-", linewidth=0.5, alpha=0.7, label="RLS")
    ax.axvline(tc, color="black", linestyle="--", linewidth=1.5, label=f"Change t={tc}")
    ax.axvline(te, color="green", linestyle=":", linewidth=1, label=f"Freeze t={te}")
    ax.set_xlabel("Sample t"); ax.set_ylabel(r"$\|e\|^2$")
    ax.set_title("Residual Norm: LMS vs RLS")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)

    # Panel 2: CUSUM comparison
    ax = axes[0, 1]
    ax.plot(result["cusum_lms"], "b-", linewidth=1.0, label="LMS CUSUM")
    ax.plot(result["cusum_rls"], "r-", linewidth=1.0, label="RLS CUSUM")
    ax.axhline(result["th_lms"], color="blue", linestyle="--", linewidth=1, alpha=0.5,
               label=f"LMS th={result['th_lms']:.2e}")
    ax.axhline(result["th_rls"], color="red", linestyle="--", linewidth=1, alpha=0.5,
               label=f"RLS th={result['th_rls']:.2e}")
    ax.axvline(tc, color="black", linestyle=":", linewidth=1.5)
    ax.set_xlabel("Sample t"); ax.set_title("CUSUM Statistic"); ax.legend(fontsize=7); ax.grid(alpha=0.3)

    # Panel 3: Convergence (first 50 samples, LMS vs RLS)
    ax = axes[0, 2]
    n_show = min(50, te)
    ax.semilogy(range(n_show), result["residuals_lms"][:n_show], "b-", linewidth=1.0, label="LMS")
    ax.semilogy(range(n_show), result["residuals_rls"][:n_show], "r-", linewidth=1.0, label="RLS")
    ax.set_xlabel("Sample t"); ax.set_ylabel(r"$\|e\|^2$ (log)")
    ax.set_title("Initial Convergence (first 50 samples)")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)

    # Panel 4: Pre/post residual distributions (LMS)
    ax = axes[1, 0]
    pre_l = result["residuals_lms"][te:tc]
    post_l = result["residuals_lms"][tc:min(tc+100, T)]
    ax.hist(pre_l, bins=25, alpha=0.5, density=True, color="blue", label="LMS pre")
    ax.hist(post_l, bins=25, alpha=0.5, density=True, color="cyan", label="LMS post")
    ax.set_xlabel(r"$\|e\|^2$"); ax.set_title("LMS: Residual Distribution")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)

    # Panel 5: Pre/post residual distributions (RLS)
    ax = axes[1, 1]
    pre_r = result["residuals_rls"][te:tc]
    post_r = result["residuals_rls"][tc:min(tc+100, T)]
    ax.hist(pre_r, bins=25, alpha=0.5, density=True, color="red", label="RLS pre")
    ax.hist(post_r, bins=25, alpha=0.5, density=True, color="orange", label="RLS post")
    ax.set_xlabel(r"$\|e\|^2$"); ax.set_title("RLS: Residual Distribution")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)

    # Panel 6: Summary table
    ax = axes[1, 2]; ax.axis("off")
    lm = result["LMS"]; rm = result["RLS"]
    lines = [
        "Algorithm Comparison Summary",
        "",
        f"Network: {result['N']}-bus, K={result['K']}",
        f"Change: {result['n_ties']} ties closed",
        f"SNR: {result['snr_db']} dB",
        "",
        f"{'Metric':>22s}  {'LMS':>10s}  {'RLS':>10s}",
        f"{'─'*22}  {'─'*10}  {'─'*10}",
        f"{'Pre-change μ':>22s}  {lm['pre_mean']:>10.5f}  {rm['pre_mean']:>10.5f}",
        f"{'Post-change μ':>22s}  {lm['post_mean']:>10.5f}  {rm['post_mean']:>10.5f}",
        f"{'Ratio (post/pre)':>22s}  {lm['ratio']:>10.2f}x  {rm['ratio']:>10.2f}x",
        f"{'Detection SNR':>22s}  {lm['snr']:>10.2f}σ  {rm['snr']:>10.2f}σ",
        f"{'Convergence residual':>22s}  {lm['convergence_residual']:>10.5f}  {rm['convergence_residual']:>10.5f}",
        f"{'Compute time':>22s}  {lm['time_s']:>9.3f}s  {rm['time_s']:>9.3f}s",
        f"{'Per-sample time':>22s}  {lm['time_s']/T*1000:>9.3f}ms  {rm['time_s']/T*1000:>9.3f}ms",
        "",
        f"LMS params: μ={result['mu_lms']}",
        f"RLS params: λ={result['lam_rls']}, δ=100",
    ]
    ax.text(0.05, 0.95, "\n".join(lines), transform=ax.transAxes,
            fontsize=8.5, verticalalignment="top", fontfamily="monospace")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.savefig(save_path.replace(".png", ".svg"), bbox_inches="tight")
    print(f"Figure saved to {save_path}")


# ===========================================================================
# 8. Parameter Sweep
# ===========================================================================

def sweep_forgetting_factor(T=300, t_change=150):
    """Sweep RLS forgetting factor λ and compare detection performance."""
    print("\n--- RLS Forgetting Factor Sweep ---")
    print(f"{'λ':>8s}  {'pre μ':>10s}  {'post μ':>10s}  {'ratio':>8s}  {'SNR':>8s}  {'time':>8s}")
    for lam in [0.95, 0.99, 0.995, 1.0]:
        r = run_comparison(T=T, t_change=t_change, lam_rls=lam, seed=42)
        rm = r["RLS"]
        print(f"{lam:>8.3f}  {rm['pre_mean']:>10.5f}  {rm['post_mean']:>10.5f}  "
              f"{rm['ratio']:>8.2f}  {rm['snr']:>8.2f}  {rm['time_s']:>7.3f}s")


def sweep_lms_stepsize(T=300, t_change=150):
    """Sweep LMS step size μ and compare detection performance."""
    print("\n--- LMS Step Size Sweep ---")
    print(f"{'μ':>8s}  {'pre μ':>10s}  {'post μ':>10s}  {'ratio':>8s}  {'SNR':>8s}  {'time':>8s}")
    for mu in [0.001, 0.005, 0.01, 0.05, 0.1]:
        r = run_comparison(T=T, t_change=t_change, mu_lms=mu, lam_rls=0.995, seed=42)
        lm = r["LMS"]
        print(f"{mu:>8.3f}  {lm['pre_mean']:>10.5f}  {lm['post_mean']:>10.5f}  "
              f"{lm['ratio']:>8.2f}  {lm['snr']:>8.2f}  {lm['time_s']:>7.3f}s")


# ===========================================================================
# 9. Main
# ===========================================================================

def main():
    print("=" * 60)
    print("Graph LMS vs RLS — Topology Change Detection")
    print("=" * 60)

    T, t_change = 300, 150
    K = 5

    # ---- Base comparison ----
    print(f"\n[1/3] Base comparison (K={K}, μ=0.01, λ=0.995, 5 ties)...")
    result = run_comparison(T=T, t_change=t_change, n_ties=5,
                             load_std=0.2, noise_snr_db=25.0, K=K,
                             mu_lms=0.01, lam_rls=0.995, seed=42)

    lm = result["LMS"]; rm = result["RLS"]
    print(f"\n{'':>20s}  {'LMS':>12s}  {'RLS':>12s}")
    print(f"  {'Pre-change μ':>18s}  {lm['pre_mean']:>12.5f}  {rm['pre_mean']:>12.5f}")
    print(f"  {'Post-change μ':>18s}  {lm['post_mean']:>12.5f}  {rm['post_mean']:>12.5f}")
    print(f"  {'Ratio (post/pre)':>18s}  {lm['ratio']:>11.2f}x  {rm['ratio']:>11.2f}x")
    print(f"  {'Detection SNR':>18s}  {lm['snr']:>11.2f}σ  {rm['snr']:>11.2f}σ")
    print(f"  {'Compute time':>18s}  {lm['time_s']:>11.3f}s  {rm['time_s']:>11.3f}s")
    print(f"  {'Per-sample':>18s}  {lm['time_s']/T*1000:>10.3f}ms  {rm['time_s']/T*1000:>10.3f}ms")

    # ---- Parameter sweeps ----
    print(f"\n[2/3] RLS forgetting factor sweep...")
    sweep_forgetting_factor(T=T, t_change=t_change)

    # ---- Plot ----
    print(f"\n[3/3] Generating comparison figure...")
    plot_comparison(result, "mvp_comparison.png")

    print("\nComparison complete.")


if __name__ == "__main__":
    main()
