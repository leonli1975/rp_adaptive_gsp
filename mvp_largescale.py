"""
Large-Scale Graph LMS Verification (up to 8500 nodes)

Tests computational scaling of the polynomial Graph LMS on synthetic
distribution-like graphs. Measures per-sample computation time and
memory usage across network sizes, verifying O(KN) complexity.

Generates bandlimited graph signals to simulate smooth voltage profiles,
then detects topology changes (edge removals) using the freeze-based
normalized residual method.
"""

import numpy as np
import networkx as nx
from scipy import sparse
from scipy.sparse import linalg as spla
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
   "text.usetex": True,                # 启用 LaTeX 渲染
    "font.family": "serif",             # 使用 Computer Modern 等标准衬线字体
    "font.serif": ["Computer Modern"],  # 明确指定，与 LaTeX 正文一致
    "pgf.texsystem": "pdflatex",        # 指定使用 pdfLaTeX (默认就是，可省略)
    # 以下优化使导出的 PDF 更干净
    "pgf.rcfonts": False,               # 不使用 Matplotlib 的默认字体，完全听从 LaTeX
    "pdf.fonttype": 42,                 # 确保输出 Type 42 (TrueType) 字体，兼容性好
    "font.size": 30,           # 基础字体
    "axes.labelsize": 30,      # 坐标轴标签
    "axes.titlesize": 34,      # 坐标轴标题
    "xtick.labelsize": 24,     # X轴刻度
    "ytick.labelsize": 24,     # Y轴刻度
    "legend.fontsize": 22,     # 图例
    "figure.titlesize": 32,    # 图形标题（fig.suptitle）
})

import time
import gc


# ===========================================================================
# Graph Construction
# ===========================================================================

def build_synthetic_distribution_graph(N, seed=42):
    """Build a sparse distribution-like graph.

    Constructs a random tree as the radial backbone, then adds a small
    number of random edges to simulate tie switches (loops).
    Edge weights are random admittance magnitudes.

    Returns
    -------
    W : sparse (N, N) adjacency matrix
    L : sparse normalized Laplacian
    G_nx : networkx Graph
    """
    rng = np.random.default_rng(seed)

    # Build random tree (radial backbone)
    try:
        G = nx.random_tree(N, seed=seed)
    except AttributeError:
        G = nx.random_labeled_tree(N, seed=seed)

    # Add tie switches (~5% of N edges to create mild meshing)
    n_ties = int(N * 0.05)
    existing = set(G.edges())
    for _ in range(n_ties):
        u, v = rng.integers(0, N, 2)
        if u != v and (u, v) not in existing and (v, u) not in existing:
            G.add_edge(u, v)
            existing.add((u, v))

    # Assign edge weights (random admittances in [0.1, 1.0])
    for u, v in G.edges():
        G[u][v]["weight"] = rng.uniform(0.1, 1.0)

    # Build sparse adjacency matrix
    row, col, data = [], [], []
    for u, v in G.edges():
        w = G[u][v].get("weight", 1.0)
        row.extend([u, v]); col.extend([v, u]); data.extend([w, w])
    W = sparse.csr_matrix((data, (row, col)), shape=(N, N))

    # Normalized Laplacian
    deg = np.array(W.sum(axis=1)).flatten()
    dis = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1.0)), 0.0)
    L = sparse.eye(N) - sparse.diags(dis) @ W @ sparse.diags(dis)

    avg_deg = W.nnz / N
    print(f"  Graph: N={N}, |E|={G.number_of_edges()}, "
          f"avg deg={avg_deg:.1f}, ties={n_ties}")
    return W, L, G


# ===========================================================================
# Bandlimited Graph Signal Generation
# ===========================================================================

def generate_bandlimited_signals(L, n_samples, rng, bandwidth=None, snr_db=30.0):
    """Generate smooth (bandlimited) graph signals.

    Computes B lowest-frequency eigenvectors of L, then generates random
    linear combinations. This produces signals that are smooth on the graph
    (analogous to voltage angle profiles in distribution networks).

    Parameters
    ----------
    L : sparse (N, N) normalized Laplacian
    n_samples : int
    bandwidth : int or None
        Number of low-frequency components. If None, uses N//10.
    snr_db : float
        Signal-to-noise ratio in dB for additive noise.

    Returns
    -------
    V : ndarray (n_samples, N)
        Noisy bandlimited signals, centered per sample.
    B : int
        Actual bandwidth used.
    """
    N = L.shape[0]
    if bandwidth is None:
        bandwidth = max(5, N // 10)
    B = min(bandwidth, N - 1)

    # Compute B+1 smallest eigenvectors
    t0 = time.time()
    evals, evecs = spla.eigsh(L, k=B, which="SM")
    eig_time = time.time() - t0

    # Generate random coefficients for each sample
    V = np.zeros((n_samples, N))
    for t in range(n_samples):
        coeffs = rng.normal(0, 1.0, B)  # random coefficients
        V[t] = evecs @ coeffs

    # Add noise
    sig_pow = np.mean(V ** 2)
    noise_std = np.sqrt(max(sig_pow, 1e-8) / (10 ** (snr_db / 10)))
    V += rng.normal(0, noise_std, V.shape)
    V -= V.mean(axis=1, keepdims=True)

    return V, B, eig_time


# ===========================================================================
# Graph LMS (efficient, for large-scale timing)
# ===========================================================================

class TimedGraphLMS:
    """Graph LMS with built-in per-sample timing."""

    def __init__(self, L, K=5, mu=0.01):
        self.N = L.shape[0]; self.K = K; self.mu = mu
        self.S = sparse.eye(self.N, format="csr") - L
        self.h = np.zeros((K, self.N))
        # Precompute S^k
        t0 = time.time()
        self._Sp = [sparse.eye(self.N, format="csr")]
        for _ in range(1, K):
            self._Sp.append(self._Sp[-1] @ self.S)
        self._precomp_time = time.time() - t0
        self.update_times = []
        self.filter_times = []

    def filter(self, y, h=None):
        if h is None: h = self.h
        yh = np.zeros(self.N)
        for k in range(1, self.K):
            yh += h[k] * (self._Sp[k] @ y)
        return yh

    def update(self, y):
        t0 = time.time()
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
        self.update_times.append(time.time() - t0)
        return yh, float(np.dot(e, e))


# ===========================================================================
# Scaling Benchmark
# ===========================================================================

def benchmark_scaling(N_values, K=5, n_test=50):
    """Measure per-sample computation time across graph sizes.

    For each N, builds a graph, creates the LMS, runs n_test updates,
    and records the average update time.
    """
    results = []
    print(f"\n{'='*60}")
    print(f"Scaling benchmark: Graph LMS (K={K})")
    print(f"{'N':>6s}  {'Time/sample':>12s}  {'Filter/sample':>14s}  "
          f"{'Precomp':>10s}  {'Mem (MB)':>10s}")
    print(f"{'─'*6}  {'─'*12}  {'─'*14}  {'─'*10}  {'─'*10}")

    for N in N_values:
        # Build graph
        t0 = time.time()
        _, L, _ = build_synthetic_distribution_graph(N, seed=42)
        graph_t = time.time() - t0

        # Create LMS
        lms = TimedGraphLMS(L, K=K, mu=0.01)

        # Run test samples
        rng = np.random.default_rng(42)
        t0 = time.time()
        for _ in range(n_test):
            y = rng.normal(0, 1, N)
            y -= y.mean()
            _, _ = lms.update(y)
        total_t = time.time() - t0
        avg_update = np.mean(lms.update_times) * 1000  # ms

        # Filter time (separate)
        filter_times = []
        for _ in range(n_test):
            y = rng.normal(0, 1, N); y -= y.mean()
            t0 = time.time()
            _ = lms.filter(y)
            filter_times.append(time.time() - t0)
        avg_filter = np.mean(filter_times) * 1000  # ms

        # Memory estimate
        mem_mb = sum(a.data.nbytes + a.indices.nbytes + a.indptr.nbytes
                     for a in lms._Sp) / 1e6
        mem_mb += lms.h.nbytes / 1e6

        results.append({
            "N": N, "avg_update_ms": avg_update, "avg_filter_ms": avg_filter,
            "precomp_s": lms._precomp_time, "mem_mb": mem_mb,
            "graph_time_s": graph_t,
        })

        print(f"{N:>6d}  {avg_update:>11.3f}ms  {avg_filter:>13.3f}ms  "
              f"{lms._precomp_time:>9.2f}s  {mem_mb:>9.1f}MB")

    return results


# ===========================================================================
# Detection on Large Graph
# ===========================================================================

def run_detection_large(N, K=5, mu=0.01, bandwidth=None, snr_db=30.0):
    """Run freeze-based detection on a single large graph."""
    print(f"\n{'='*60}")
    print(f"Detection on N={N} graph (K={K}, μ={mu}, SNR={snr_db}dB)")
    print(f"{'='*60}")

    seed = 42
    rng = np.random.default_rng(seed)

    # Build pre-change graph
    W, L, G = build_synthetic_distribution_graph(N, seed=seed)

    # Build post-change graph: remove some edges
    G_post = G.copy()
    n_remove = max(5, int(G.number_of_edges() * 0.03))
    existing = list(G_post.edges())
    rng.shuffle(existing)
    removed = 0
    for u, v in existing:
        if removed >= n_remove:
            break
        # Only remove if graph stays connected (for tie switches, not backbone)
        G_post.remove_edge(u, v)
        if nx.is_connected(G_post):
            removed += 1
        else:
            G_post.add_edge(u, v)

    row, col, data = [], [], []
    for u, v in G_post.edges():
        w = G_post[u][v].get("weight", 1.0)
        row.extend([u, v]); col.extend([v, u]); data.extend([w, w])
    W_post = sparse.csr_matrix((data, (row, col)), shape=(N, N))
    deg = np.array(W_post.sum(axis=1)).flatten()
    dis = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1.0)), 0.0)
    L_post = sparse.eye(N) - sparse.diags(dis) @ W_post @ sparse.diags(dis)

    print(f"  Removed {removed} edges ({(removed/G.number_of_edges())*100:.1f}% of pre-change)")

    # Generate bandlimited signals with topology change
    T = 300; t_change = 150
    train_end = int(t_change * 0.8)

    print(f"  Generating pre-change signals...")
    V_pre, B, eig_t = generate_bandlimited_signals(L, t_change, rng,
                                                     bandwidth=bandwidth, snr_db=snr_db)
    print(f"  Bandwidth B={B}, eigendecomp: {eig_t:.1f}s")

    print(f"  Generating post-change signals...")
    V_post, _, _ = generate_bandlimited_signals(L_post, T - t_change, rng,
                                                   bandwidth=B, snr_db=snr_db)
    V = np.vstack([V_pre, V_post])

    # Run LMS detection
    print(f"  Training LMS...")
    lms = TimedGraphLMS(L, K=K, mu=mu)
    for t in range(train_end):
        lms.update(V[t])

    h_frozen = lms.h.copy()
    print(f"  Running freeze detection...")
    res_raw = np.zeros(T); res_norm = np.zeros(T)
    for t in range(train_end, T):
        yh = lms.filter(V[t], h_frozen)
        res_raw[t] = float(np.dot(V[t] - yh, V[t] - yh))
        sig_pow = max(np.dot(V[t], V[t]), 1e-12)
        res_norm[t] = res_raw[t] / sig_pow

    # Metrics
    pre_m = np.mean(res_norm[train_end:t_change])
    post_m = np.mean(res_norm[t_change:min(t_change+50, T)])
    pre_s = np.std(res_norm[train_end:t_change])
    ratio = post_m / max(pre_m, 1e-12)
    snr = (post_m - pre_m) / max(pre_s, 1e-12)

    avg_update = np.mean(lms.update_times[:train_end]) * 1000  # ms
    avg_filter = np.mean([
        time.time() - time.time()  # placeholder, measure separately
    ])

    # Measure filter time
    ftimes = []
    for t in range(train_end, T):
        t0 = time.time(); _ = lms.filter(V[t], h_frozen); ftimes.append(time.time() - t0)
    avg_filter = np.mean(ftimes) * 1000

    print(f"\n  Results:")
    print(f"    Norm Res: {pre_m:.6f} → {post_m:.6f} (ratio={ratio:.2f}x, SNR={snr:.2f}σ)")
    print(f"    Update time: {avg_update:.3f}ms/sample")
    print(f"    Filter time: {avg_filter:.3f}ms/sample")
    print(f"    Precomp S^k time: {lms._precomp_time:.2f}s")
    print(f"    Eigendecomp time: {eig_t:.1f}s")

    feasible = avg_update < 20.0  # 50Hz PMU rate
    print(f"    Real-time feasible (50Hz): {'✓' if feasible else '✗'}")

    return {
        "N": N, "K": K, "mu": mu, "B": B,
        "pre_mean": pre_m, "post_mean": post_m,
        "ratio": ratio, "snr": snr,
        "avg_update_ms": avg_update, "avg_filter_ms": avg_filter,
        "precomp_s": lms._precomp_time, "eig_time_s": eig_t,
        "removed_edges": removed,
        "residuals_norm": res_norm,
        "feasible_50hz": feasible,
    }


# ===========================================================================
# Plotting
# ===========================================================================

def plot_results(scale_results, detect_results):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Scaling: time vs N
    ax = axes[0, 0]
    Ns = [r["N"] for r in scale_results]
    update_ms = [r["avg_update_ms"] for r in scale_results]
    filter_ms = [r["avg_filter_ms"] for r in scale_results]

    ax.loglog(Ns, update_ms, "bo-", linewidth=2, markersize=6, label="Update")
    ax.loglog(Ns, filter_ms, "rs--", linewidth=2, markersize=6, label="Filter")

    # Fit O(N) reference line
    N_ref = np.array(Ns)
    ref_line = update_ms[-1] * N_ref / N_ref[-1]
    ax.loglog(N_ref, ref_line, "k:", linewidth=1, label=r"$O(N)$ reference")

    ax.set_xlabel("Graph size N"); ax.set_ylabel("Time per sample (ms)")
    ax.set_title("Graph LMS Computational Scaling"); ax.legend(); ax.grid(alpha=0.3)

    # Scaling: memory vs N
    ax = axes[0, 1]
    mems = [r["mem_mb"] for r in scale_results]
    ax.loglog(Ns, mems, "go-", linewidth=2, markersize=6)
    ax.set_xlabel("Graph size N"); ax.set_ylabel("Memory (MB)")
    ax.set_title(r"Graph LMS Memory Scaling ($S^k$ matrices)"); ax.grid(alpha=0.3)

    # Detection residual for largest graph
    if detect_results:
        ax = axes[1, 0]
        r = detect_results[-1] if isinstance(detect_results, list) else detect_results
        T = len(r["residuals_norm"])
        tc = 150
        train = int(tc * 0.8)
        ax.plot(np.arange(train, T), r["residuals_norm"][train:], "b-", linewidth=0.5)
        ax.axvline(tc, color="red", linestyle="--", linewidth=2)
        ax.axvline(train, color="green", linestyle=":", linewidth=1)
        ax.set_xlabel("Sample t"); ax.set_ylabel(r"$\|e\|^2/\|y\|^2$")
        ax.set_title(rf"N={r['N']}: Detection (ratio={r['ratio']:.1f}$\times$, SNR={r['snr']:.1f}$\sigma$)")
        ax.grid(alpha=0.3)

    # Summary table
    ax = axes[1, 1]; ax.axis("off")
    lines = [
        "Large-Scale Graph LMS Verification",
        "Scaling Results:",
        f"{'N':>4s}  {'Update':>7s}  {'Filter':>7s}  {'Mem':>5s}",
        f"{'-'*4}  {'-'*7}  {'-'*7}  {'-'*5}",
    ]
    for r in scale_results:
        lines.append(f"{r['N']:>6d}  {r['avg_update_ms']:>9.3f}ms  "
                     f"{r['avg_filter_ms']:>9.3f}ms  {r['mem_mb']:>7.1f}MB")

    if detect_results:
        r = detect_results[-1] if isinstance(detect_results, list) else detect_results
        lines += [
            "",
            f"Detection (N={r['N']}):",
            rf"  Ratio: {r['ratio']:.2f}$\times$, SNR: {r['snr']:.2f}$\sigma$",
            f"  Bandwidth B={r['B']}, edges removed={r['removed_edges']}",
            f"  Real-time @50Hz: {'YES' if r['feasible_50hz'] else 'NO'}",
            f"  Eigendecomposition: {r['eig_time_s']:.1f}s (one-time)",
        ]
    ax.text(-0.1, 1.2, "\n".join(lines), transform=ax.transAxes,
            fontsize=20, verticalalignment="top", fontfamily="monospace")

    plt.tight_layout()
    plt.savefig("mvp_largescale_results.pdf", bbox_inches="tight",backend='pgf')
    plt.savefig("mvp_largescale_results.png", dpi=150, bbox_inches="tight")
    print(f"\nFigure saved to mvp_largescale_results.png")


# ===========================================================================
# Main
# ===========================================================================

def main():
    print("=" * 60)
    print("Large-Scale Graph LMS Verification (up to 8500 nodes)")
    print("=" * 60)

    # ---- Scaling benchmark ----
    N_values = [33, 123, 500, 1000, 2000, 5000, 8500]
    K = 5

    scale_results = benchmark_scaling(N_values, K=K, n_test=50)

    # ---- Detection on largest feasible graph ----
    # For eigendecomposition reasons, run detection up to N=2000
    # (eigendecomp for 8500 would take hours)
    detect_N = 2000
    gc.collect()
    detect_result = run_detection_large(detect_N, K=K, mu=0.01,
                                          bandwidth=50, snr_db=30.0)

    # ---- Extrapolation ----
    print(f"\n{'='*60}")
    print(f"Extrapolation to urban-scale distribution networks")
    print(f"{'='*60}")

    # Fit linear model: time ≈ α * N + β
    Ns = np.array([r["N"] for r in scale_results])
    ts = np.array([r["avg_update_ms"] for r in scale_results])
    coeffs = np.polyfit(Ns, ts, 1)
    alpha, beta = coeffs

    for target_N in [8500, 20000, 50000, 100000]:
        est_time = alpha * target_N + beta
        feasible = est_time < 20.0
        print(f"  N={target_N:>6d}: est {est_time:.2f}ms/sample "
              f"{'✓ 50Hz' if feasible else '✗ >20ms'}")

    # ---- Plot ----
    plot_results(scale_results, detect_result)

    print(f"\n{'='*60}")
    print("Large-scale verification complete.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
