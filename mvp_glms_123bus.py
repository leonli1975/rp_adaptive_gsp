"""
MVP Extension: Graph LMS Topology Detection on IEEE 123-Bus Scale
Synthetic radial distribution network (123 nodes)

Validates the graph LMS approach scales from 33 to 123 nodes.
"""

import numpy as np
import pandapower as pp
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

# ---------------------------------------------------------------------------
# 1. Synthetic Radial Distribution Network Generator
# ---------------------------------------------------------------------------

def create_synthetic_radial_network(n_buses=123, base_kv=12.66, seed=42):
    """Create a random-tree radial distribution network.

    Each node (bus 1..N-1) connects to a random earlier node, forming a tree.
    Tie switches (normally open) connect random pairs of nodes.
    """
    rng = np.random.default_rng(seed)
    net = pp.create_empty_network()

    for i in range(n_buses):
        pp.create_bus(net, vn_kv=base_kv, name=f"Bus_{i}")

    # Random spanning tree
    for i in range(1, n_buses):
        parent = rng.integers(0, i)
        r = rng.uniform(0.1, 1.0)
        x = rng.uniform(0.05, 0.7)
        length = rng.uniform(0.5, 2.0)
        pp.create_line_from_parameters(net, from_bus=parent, to_bus=i,
                                        length_km=length, r_ohm_per_km=r,
                                        x_ohm_per_km=x, c_nf_per_km=10.0,
                                        max_i_ka=0.5)

    pp.create_ext_grid(net, bus=0, vm_pu=1.0, va_degree=0.0)

    for i in range(1, n_buses):
        pp.create_load(net, bus=i, p_mw=rng.uniform(0.01, 0.2),
                        q_mvar=rng.uniform(0.005, 0.1))

    # Tie switches (normally open)
    n_ties = min(n_buses // 10, 15)
    for _ in range(n_ties):
        u, v = rng.integers(1, n_buses), rng.integers(1, n_buses)
        if u != v:
            pp.create_line_from_parameters(net, from_bus=u, to_bus=v,
                                            length_km=rng.uniform(1.0, 3.0),
                                            r_ohm_per_km=rng.uniform(0.1, 1.0),
                                            x_ohm_per_km=rng.uniform(0.05, 0.7),
                                            c_nf_per_km=10.0, max_i_ka=0.5,
                                            in_service=False)
    return net


# ---------------------------------------------------------------------------
# 2. Graph Construction
# ---------------------------------------------------------------------------

def build_graph_from_net(net) -> Tuple[sparse.spmatrix, sparse.spmatrix]:
    """Build (adjacency W, normalized Laplacian L_norm) from pandapower net."""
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


# ---------------------------------------------------------------------------
# 3. Data Generation with Load Variation
# ---------------------------------------------------------------------------

def generate_samples(net, n_samples, rng, load_std=0.2, noise_snr_db=25.0):
    """Generate voltage angle samples with random load variations + noise."""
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


# ---------------------------------------------------------------------------
# 4. Per-Node Graph LMS Filter
# ---------------------------------------------------------------------------

class GraphLMS:
    """Node-domain polynomial graph LMS with per-node coefficients.

    h shape: (K, N) — each node i has its own K taps h_{0,i}..h_{K-1,i}.
    h[0,:] = 0 frozen (no direct passthrough).
    """

    def __init__(self, L: sparse.spmatrix, K=5, mu=0.01):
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


# ---------------------------------------------------------------------------
# 5. CUSUM Detection
# ---------------------------------------------------------------------------

def cusum_detect(residuals, t_change, baseline_start, baseline_end, k=5.0):
    baseline = residuals[baseline_start:baseline_end]
    mu0, sigma0 = np.mean(baseline), np.std(baseline)
    threshold = k * sigma0
    cusum = np.zeros(len(residuals)); S = 0.0; dt = None
    for t in range(len(residuals)):
        S = max(0.0, S + (residuals[t] - mu0))
        cusum[t] = S
        if S > threshold and dt is None and t >= t_change:
            dt = t
    return dt, cusum, threshold, mu0, sigma0


# ---------------------------------------------------------------------------
# 6. Pipeline
# ---------------------------------------------------------------------------

def run_pipeline(net_before, net_after, n_ties_closed, T=300, t_change=150,
                 load_std=0.2, noise_snr_db=25.0, K=5, mu=0.01, seed=42):
    """Full detection pipeline: generate data, train LMS, freeze, detect."""
    rng = np.random.default_rng(seed)
    _, L = build_graph_from_net(net_before)
    N = net_before.bus.shape[0]
    train_end = int(t_change * 0.8)

    t0 = time.time()
    V_pre = generate_samples(net_before, t_change, rng, load_std, noise_snr_db)
    V_post = generate_samples(net_after, T - t_change, rng, load_std, noise_snr_db)
    t_gen = time.time() - t0

    V = np.vstack([V_pre, V_post])
    glms = GraphLMS(L, K=K, mu=mu)
    residuals = np.zeros(T)

    t0 = time.time()
    for t in range(train_end):
        _, residuals[t] = glms.update(V[t])
    h_frozen = glms.h.copy()
    for t in range(train_end, T):
        yh = glms.filter(V[t], h_frozen)
        residuals[t] = float(np.dot(V[t] - yh, V[t] - yh))
    t_lms = time.time() - t0

    dt, cusum, th, mu0, sigma0 = cusum_detect(residuals, t_change, train_end, t_change)

    pre = residuals[train_end:t_change]
    post = residuals[t_change:min(t_change + 100, T)]
    result = {
        "N": N, "T": T, "t_change": t_change,
        "n_ties_closed": n_ties_closed,
        "pre_mean": np.mean(pre), "pre_std": np.std(pre),
        "post_mean": np.mean(post), "post_std": np.std(post),
        "ratio": np.mean(post) / max(np.mean(pre), 1e-12),
        "detection_snr": (np.mean(post) - np.mean(pre)) / max(np.std(pre), 1e-12),
        "detection_time": dt,
        "delay": (dt - t_change) if dt is not None else None,
        "time_gen_s": t_gen, "time_lms_s": t_lms,
    }
    return result, residuals, cusum, th


# ---------------------------------------------------------------------------
# 7. Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("Graph LMS Topology Detection — IEEE 123-Bus Scale")
    print("=" * 60)

    N_BUSES = 123
    N_TIES_CLOSED = 12  # close all tie switches

    # Build networks
    print(f"\n[1/4] Building synthetic {N_BUSES}-bus radial distribution network...")
    net_before = create_synthetic_radial_network(N_BUSES, seed=42)
    pp.runpp(net_before, numba=False)
    print(f"  Pre-change: {net_before.bus.shape[0]} buses, "
          f"{net_before.line['in_service'].sum()} lines in service")

    net_after = create_synthetic_radial_network(N_BUSES, seed=42)
    open_idx = net_after.line.index[net_after.line["in_service"] == False].tolist()
    for idx in open_idx[:N_TIES_CLOSED]:
        net_after.line.at[idx, "in_service"] = True
    pp.runpp(net_after, numba=False)
    print(f"  Post-change: +{N_TIES_CLOSED} ties closed, "
          f"{net_after.line['in_service'].sum()} lines total, "
          f"PF converged: {net_after.converged}")

    # Run pipeline
    T, t_change = 300, 150
    print(f"\n[2/4] Generating {T} samples with load variation...")
    result, residuals, cusum, threshold = run_pipeline(
        net_before, net_after, N_TIES_CLOSED, T=T, t_change=t_change,
        load_std=0.01, noise_snr_db=30.0, K=5, mu=0.01, seed=42)

    print(f"  Data generation: {result['time_gen_s']:.1f}s")
    print(f"  LMS processing:  {result['time_lms_s']:.1f}s")
    print(f"  Per-sample LMS:  {result['time_lms_s']/T*1000:.2f} ms")

    # Results
    print(f"\n[3/4] Detection results:")
    print(f"  Pre-change  μ = {result['pre_mean']:.6f}  σ = {result['pre_std']:.6f}")
    print(f"  Post-change μ = {result['post_mean']:.6f}  σ = {result['post_std']:.6f}")
    print(f"  Ratio (post/pre) = {result['ratio']:.2f}x")
    print(f"  Detection SNR    = {result['detection_snr']:.2f} σ")
    if result['detection_time'] is not None:
        print(f"  Detected at t = {result['detection_time']}  "
              f"(delay = {result['delay']} samples)")
    else:
        print(f"  NOT DETECTED")

    # CUSUM threshold sweep
    print(f"\n[4/4] CUSUM threshold sweep:")
    train_end = int(t_change * 0.8)
    print(f"  {'k':>5s}  {'threshold':>10s}  {'delay':>8s}")
    for k in [2, 3, 4, 5, 6, 8, 10, 15, 20]:
        dt, _, th, _, _ = cusum_detect(residuals, t_change, train_end, t_change, k)
        d = dt - t_change if dt is not None else "--"
        print(f"  {k:5.1f}  {th:10.4e}  {str(d):>8s}")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax = axes[0]
    ax.plot(residuals, "b-", linewidth=0.5, alpha=0.7)
    ax.axvline(t_change, color="red", linestyle="--", linewidth=2,
               label=f"Topology change (t={t_change})")
    ax.axhline(result['pre_mean'], color="blue", linestyle="--", alpha=0.5,
               label=f"Pre μ={result['pre_mean']:.4f}")
    ax.axhline(result['post_mean'], color="red", linestyle="--", alpha=0.5,
               label=f"Post μ={result['post_mean']:.4f}")
    ax.set_xlabel("Sample t"); ax.set_ylabel(r"$\|e\|^2$")
    ax.set_title(f"Residual — {N_BUSES}-Bus Network"); ax.legend(fontsize=7); ax.grid(alpha=0.3)

    ax = axes[1]
    ax.plot(cusum, "g-", linewidth=1.0)
    ax.axhline(threshold, color="red", linestyle="--", linewidth=1.5,
               label=f"Th={threshold:.2e}")
    ax.axvline(t_change, color="red", linestyle=":", linewidth=1.5)
    if result['detection_time'] is not None:
        ax.axvline(result['detection_time'], color="orange", linestyle="--",
                   linewidth=1.5, label=f"Detect t={result['detection_time']}")
    ax.set_xlabel("Sample t"); ax.set_title("CUSUM"); ax.legend(fontsize=7); ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("mvp_results_123bus.svg", dpi=150, bbox_inches="tight")
    plt.savefig("mvp_results_123bus.png", dpi=150, bbox_inches="tight")
    print(f"\nFigure saved to mvp_results_123bus.png")
    print("=" * 60)


if __name__ == "__main__":
    main()
