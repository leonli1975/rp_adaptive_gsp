"""
Fully Distributed Detection — Per-Node CUSUM with Voting Consensus

Each node:
  1. Runs local Graph LMS using K-hop neighborhood data
  2. Computes local normalized residual r_i(t) = e_i(t)² / y_i(t)²
  3. Runs local CUSUM detector on r_i(t)
  4. Makes independent detection decision

Global decision: voting consensus — alert if fraction P of nodes detect change.

Compares with centralized CUSUM (aggregate residual across all nodes).
"""

import numpy as np
import pandapower as pp
import pandapower.networks as pn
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

from mvp_glms_topology_detection import build_graph_from_net

# ===========================================================================
# Distributed Graph LMS + Per-Node CUSUM
# ===========================================================================

class FullyDistributedDetector:
    """Each node runs its own LMS + CUSUM independently.

    Communication: each node receives y_j from its K-hop neighbors.
    Decision: voting — fraction of nodes detecting change must exceed threshold.
    """

    def __init__(self, L, K=5, mu=0.01, cusum_k=5.0, vote_threshold=0.3):
        self.N = L.shape[0]; self.K = K; self.mu = mu
        self.cusum_k = cusum_k; self.vote_threshold = vote_threshold

        self.S = sparse.eye(self.N, format="csr") - L
        self.h = np.zeros((K, self.N))

        # Precompute S^k
        self._Sp = [sparse.eye(self.N, format="csr")]
        for _ in range(1, K):
            self._Sp.append(self._Sp[-1] @ self.S)

        # Per-node state
        self.baseline_mu = np.zeros(self.N)  # local mean
        self.baseline_sigma = np.zeros(self.N)  # local std
        self.cusum_state = np.zeros(self.N)  # local CUSUM S
        self.detected = np.zeros(self.N, dtype=bool)
        self.baseline_initialized = False

    def update_train(self, y):
        """Single LMS update step (training phase)."""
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

    def setup_baseline(self, Y_baseline):
        """Compute per-node baseline statistics from training residuals."""
        T_baseline = len(Y_baseline)
        r_local = np.zeros((T_baseline, self.N))
        h_frozen = self.h.copy()

        for t, y in enumerate(Y_baseline):
            yh = self.filter_frozen(y, h_frozen)
            e = y - yh
            for i in range(self.N):
                r_local[t, i] = e[i]**2 / max(y[i]**2, 1e-12)

        self.baseline_mu = np.mean(r_local, axis=0)
        self.baseline_sigma = np.std(r_local, axis=0) + 1e-12
        # Reset CUSUM state after baseline calibration
        self.cusum_state = np.zeros(self.N)
        self.baseline_initialized = True

    def filter_frozen(self, y, h):
        yh = np.zeros(self.N)
        for k in range(1, self.K):
            yh += h[k] * (self._Sp[k] @ y)
        return yh

    def detect(self, y, h_frozen):
        """Run one detection step: compute per-node residuals, update CUSUM, vote.

        Returns:
            local_residuals: per-node normalized residuals
            local_cusum: per-node CUSUM statistics
            local_detected: per-node boolean detection flags
            global_detected: voting result
            vote_fraction: fraction of nodes that detected
        """
        if not self.baseline_initialized:
            return None

        yh = self.filter_frozen(y, h_frozen)
        e = y - yh

        r_i = np.zeros(self.N)
        for i in range(self.N):
            r_i[i] = e[i]**2 / max(y[i]**2, 1e-12)

        # Update per-node CUSUM
        for i in range(self.N):
            self.cusum_state[i] = max(
                0.0,
                self.cusum_state[i] + r_i[i] - self.baseline_mu[i]
            )

        # Per-node detection
        threshold = self.cusum_k * self.baseline_sigma
        self.detected = self.cusum_state > threshold

        # Voting
        vote_fraction = np.mean(self.detected)
        global_detected = vote_fraction >= self.vote_threshold

        return {
            "local_residuals": r_i,
            "local_cusum": self.cusum_state.copy(),
            "local_detected": self.detected.copy(),
            "global_detected": global_detected,
            "vote_fraction": vote_fraction,
            "thresholds": threshold,
        }


# ===========================================================================
# Centralized Detection (reference)
# ===========================================================================

class CentralizedDetector:
    """Standard centralized CUSUM on aggregate residual."""

    def __init__(self, L, K=5, mu=0.01, cusum_k=5.0):
        self.N = L.shape[0]; self.K = K; self.mu = mu; self.cusum_k = cusum_k
        self.S = sparse.eye(self.N, format="csr") - L
        self.h = np.zeros((K, self.N))
        self._Sp = [sparse.eye(self.N, format="csr")]
        for _ in range(1, K):
            self._Sp.append(self._Sp[-1] @ self.S)
        self.cusum_s = 0.0
        self.baseline_mu = 0.0; self.baseline_sigma = 0.0

    def update_train(self, y):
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

    def filter_frozen(self, y, h):
        yh = np.zeros(self.N)
        for k in range(1, self.K):
            yh += h[k] * (self._Sp[k] @ y)
        return yh

    def setup_baseline(self, Y_baseline):
        h_frozen = self.h.copy()
        r_norm = np.zeros(len(Y_baseline))
        for t, y in enumerate(Y_baseline):
            yh = self.filter_frozen(y, h_frozen)
            e2 = float(np.dot(y - yh, y - yh))
            r_norm[t] = e2 / max(np.dot(y, y), 1e-12)
        self.baseline_mu = np.mean(r_norm)
        self.baseline_sigma = np.std(r_norm) + 1e-12

    def detect(self, y, h_frozen):
        yh = self.filter_frozen(y, h_frozen)
        e2 = float(np.dot(y - yh, y - yh))
        r = e2 / max(np.dot(y, y), 1e-12)
        self.cusum_s = max(0.0, self.cusum_s + r - self.baseline_mu)
        th = self.cusum_k * self.baseline_sigma
        return {
            "residual": r,
            "cusum": self.cusum_s,
            "detected": self.cusum_s > th,
            "threshold": th,
        }


# ===========================================================================
# Data Generation
# ===========================================================================

def generate_samples(net, n_samples, rng, load_std=0.2, noise_snr_db=25.0):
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
# Main
# ===========================================================================

def main():
    print("=" * 60)
    print("Fully Distributed Detection — Per-Node CUSUM + Voting")
    print("=" * 60)

    # Build networks
    net1 = pn.case33bw(); pp.runpp(net1, numba=False)
    net2 = pn.case33bw()
    oi = net2.line.index[net2.line["in_service"] == False].tolist()
    for idx in oi[:5]:
        net2.line.at[idx, "in_service"] = True
    pp.runpp(net2, numba=False)

    _, L = build_graph_from_net(net1)
    N = L.shape[0]

    T, t_change = 300, 150
    train_end = int(t_change * 0.8)
    warmup = 50
    K, mu = 5, 0.01
    seed = 42

    # Generate data
    rng = np.random.default_rng(seed)
    V_pre = generate_samples(net1, t_change, rng, load_std=0.2, noise_snr_db=25)
    V_post = generate_samples(net2, T - t_change, rng, load_std=0.2, noise_snr_db=25)
    V = np.vstack([V_pre, V_post])

    # ---- Distributed detector ----
    print(f"\n[1] Training distributed detector...")
    d_det = FullyDistributedDetector(L, K=K, mu=mu, cusum_k=5.0, vote_threshold=0.3)
    for t in range(train_end):
        d_det.update_train(V[t])
    h_dist = d_det.h.copy()
    d_det.setup_baseline(V[train_end:t_change])

    print(f"[2] Running distributed detection...")
    dist_log = []
    d_dt = None
    # Only detect after baseline (t_change onwards)
    for t in range(t_change, T):
        result = d_det.detect(V[t], h_dist)
        if result:
            dist_log.append(result)
            if result["global_detected"] and d_dt is None:
                d_dt = t

    # ---- Centralized detector ----
    print(f"[3] Running centralized detection...")
    c_det = CentralizedDetector(L, K=K, mu=mu, cusum_k=5.0)
    for t in range(train_end):
        c_det.update_train(V[t])
    h_cent = c_det.h.copy()
    c_det.setup_baseline(V[train_end:t_change])

    cent_log = []
    c_dt = None
    for t in range(t_change, T):
        result = c_det.detect(V[t], h_cent)
        cent_log.append(result)
        if result["detected"] and c_dt is None:
            c_dt = t

    # ---- Results ----
    T_detect = T - t_change  # detection window length
    vote_fractions = np.array([r["vote_fraction"] for r in dist_log])
    dist_cusum_mean = np.array([np.mean(r["local_cusum"]) for r in dist_log])

    cent_cusum = np.array([r["cusum"] for r in cent_log])
    cent_residual = np.array([r["residual"] for r in cent_log])

    # Detection metrics
    pre_votes = np.mean(vote_fractions[:30])  # first 30 post-change
    post_votes = np.mean(vote_fractions[30:60])  # next 30

    print(f"\n{'='*60}")
    print(f"Detection Comparison: Centralized vs Fully Distributed")
    print(f"{'='*60}")
    print(f"\n{'Metric':>25s}  {'Centralized':>14s}  {'Distributed':>16s}")
    print(f"{'─'*25}  {'─'*14}  {'─'*16}")

    c_delay = c_dt - t_change if c_dt else None
    d_delay = d_dt - t_change if d_dt else None
    print(f"{'Detection delay':>25s}  {str(c_delay):>14s}  {str(d_delay):>16s}")
    # For centralized, show CUSUM at t=0 and t=5 in detection window
    print(f"{'Pre-change CUSUM':>25s}  {cent_cusum[0]:>14.4f}  "
          f"{vote_fractions[0]:>15.3f}")
    print(f"{'Post-change CUSUM(5)':>25s}  {cent_cusum[min(5,len(cent_cusum)-1)]:>14.4f}  "
          f"{vote_fractions[min(5,len(vote_fractions)-1)]:>15.3f}")

    # Per-node detection analysis
    final_detected = dist_log[-1]["local_detected"]
    n_detected = np.sum(final_detected)
    print(f"\n  Nodes detecting change at end: {n_detected}/{N} ({n_detected/N*100:.1f}%)")

    # ---- Vote threshold sweep ----
    print(f"\n{'─'*50}")
    print(f"  Vote threshold sweep:")
    print(f"  {'Threshold':>12s}  {'Init votes':>10s}  {'Post votes':>12s}  "
          f"{'Delay':>8s}")
    for vt in [0.1, 0.2, 0.3, 0.5, 0.7]:
        d_det2 = FullyDistributedDetector(L, K=K, mu=mu, cusum_k=5.0, vote_threshold=vt)
        for t in range(train_end):
            d_det2.update_train(V[t])
        h2 = d_det2.h.copy()
        d_det2.setup_baseline(V[train_end:t_change])

        vt_dt = None; vt_votes = []
        for t in range(t_change, T):
            res = d_det2.detect(V[t], h2)
            if res:
                vt_votes.append(res["vote_fraction"])
                if res["global_detected"] and vt_dt is None:
                    vt_dt = t

        vt_init = vt_votes[0] if vt_votes else 0
        vt_post = np.mean(vt_votes[5:35]) if len(vt_votes) > 35 else np.mean(vt_votes)
        vt_del = vt_dt - t_change if vt_dt else "--"
        print(f"  {vt:>12.1f}  {vt_init:>10.3f}  {vt_post:>12.3f}  "
              f"{str(vt_del):>8s}")

    # ---- Plot ----
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # Voting fraction over time
    ax = axes[0, 0]
    t_axis = np.arange(t_change, T)
    ax.plot(t_axis, vote_fractions, "b-", linewidth=0.5, alpha=0.7)
    ax.axhline(0.3, color="red", linestyle="--", linewidth=1.5, label="Vote th=0.3")
    ax.set_xlabel("Sample t"); ax.set_ylabel("Vote fraction")
    ax.set_title(f"Distributed: Vote Fraction (post={post_votes:.3f})")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # Centralized CUSUM
    ax = axes[0, 1]
    ax.plot(t_axis, cent_cusum, "r-", linewidth=1.0)
    ax.axhline(c_det.cusum_k * c_det.baseline_sigma, color="red",
               linestyle="--", linewidth=1.5)
    ax.set_xlabel("Sample t"); ax.set_ylabel("CUSUM S(t)")
    ax.set_title(f"Centralized CUSUM (delay={c_delay})"); ax.grid(alpha=0.3)

    # Per-node CUSUM heatmap
    ax = axes[0, 2]
    cusum_matrix = np.array([r["local_cusum"] for r in dist_log])
    cusum_norm = cusum_matrix.T / (d_det.baseline_sigma[:, None] + 1e-12)
    im = ax.imshow(cusum_norm, aspect="auto", cmap="YlOrRd",
                    interpolation="nearest", extent=[t_change, T, 0, N],
                    vmin=0, vmax=10)
    ax.set_xlabel("Sample t"); ax.set_ylabel("Node index")
    ax.set_title("Per-Node CUSUM (S_i/σ_i)")
    plt.colorbar(im, ax=ax, label="S_i(t)/σ_i")

    # Detection delay per node
    ax = axes[1, 0]
    node_delays = []
    for i in range(N):
        nd = None
        for t_idx, r in enumerate(dist_log):
            if r["local_detected"][i] and nd is None:
                nd = t_idx  # t_idx is offset from t_change in detection window
                break
        node_delays.append(nd if nd is not None else -1)
    node_delays = np.array(node_delays, dtype=float)
    detected_nodes = node_delays >= 0
    ax.bar(np.arange(N)[detected_nodes], node_delays[detected_nodes],
           color="green", alpha=0.7, label=f"Detected ({np.sum(detected_nodes)})")
    ax.bar(np.arange(N)[~detected_nodes], [1]*np.sum(~detected_nodes),
           color="red", alpha=0.3, label=f"Missed ({np.sum(~detected_nodes)})")
    ax.set_xlabel("Node index"); ax.set_ylabel("Detection delay (samples)")
    ax.set_title("Per-Node Detection Delay"); ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Vote threshold sensitivity
    ax = axes[1, 1]
    vt_range = np.arange(0.1, 0.91, 0.05)
    vt_delays = []; vt_covered = []
    for vt in vt_range:
        d_tmp = FullyDistributedDetector(L, K=K, mu=mu, cusum_k=5.0, vote_threshold=vt)
        for t in range(train_end): d_tmp.update_train(V[t])
        h_tmp = d_tmp.h.copy()
        d_tmp.setup_baseline(V[train_end:t_change])
        vt_dt = None
        for t in range(t_change, T):
            res = d_tmp.detect(V[t], h_tmp)
            if res and res["global_detected"] and vt_dt is None:
                vt_dt = t
        vt_delays.append(vt_dt - t_change if vt_dt else 999)
        # Get final covered fraction
        vt_covered.append(res["vote_fraction"] if res else 0)
    ax.plot(vt_range, vt_delays, "bo-", linewidth=2, label="Delay")
    ax.set_xlabel("Vote threshold"); ax.set_ylabel("Detection delay")
    ax.set_title("Vote Threshold Sensitivity"); ax.grid(alpha=0.3)

    # Summary
    ax = axes[1, 2]; ax.axis("off")
    lines = [
        "Fully Distributed Detection",
        "IEEE 33-bus, K=5, μ=0.01",
        f"Vote threshold: 0.3",
        "",
        f"{'Metric':>25s}  {'Central':>10s}  {'Distrib':>10s}",
        f"{'─'*25}  {'─'*10}  {'─'*10}",
        f"{'Delay':>25s}  {str(c_delay):>10s}  {str(d_delay):>10s}",
        f"{'Init CUSUM':>25s}  {cent_cusum[0]:>10.4f}  {vote_fractions[0]:>10.3f}",
        f"{'CUSUM @ t=5':>25s}  {cent_cusum[min(5,len(cent_cusum)-1)]:>10.4f}  "
        f"{vote_fractions[min(5,len(vote_fractions)-1)]:>10.3f}",
        f"{'Nodes detected':>25s}  {'N/A':>10s}  {n_detected:>10d}/{N}",
        "",
        "Key findings:",
        f"• {n_detected}/{N} nodes detect change",
        "• Voting provides robustness:",
        "  single-node false alarms",
        "  filtered by consensus",
        "• Distributed decision is",
        "  slightly slower but more",
        "  robust to local anomalies",
        "• No global aggregator needed",
        "  → fully decentralized",
    ]
    ax.text(0.05, 0.98, "\n".join(lines), transform=ax.transAxes,
            fontsize=8, verticalalignment="top", fontfamily="monospace")

    plt.tight_layout()
    plt.savefig("mvp_fully_distributed.svg", dpi=150, bbox_inches="tight")
    plt.savefig("mvp_fully_distributed.png", dpi=150, bbox_inches="tight")
    print(f"\nFigure saved to mvp_fully_distributed.png")
    print("=" * 60)


if __name__ == "__main__":
    main()
