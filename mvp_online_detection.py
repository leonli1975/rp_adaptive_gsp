"""
Online Adaptive Graph LMS for Topology Change Detection
IEEE 33-bus — No freeze assumption, truly online detection

Approach:
  1. LMS continuously adapts (no freeze) — coefficients track signal statistics
  2. Monitor ||Δh(t)||² = ||h(t) - h(t-1)||²_F  — coefficient drift rate
  3. Pre-change: LMS converged → drift is small (only noise + load variation)
  4. At topology change: signal statistics change abruptly → coefficients jump
  5. CUSUM on drift rate detects the transient spike
  6. Also track: residual e(t), coefficient vector h(t), dual-filter difference

Verification: compare online drift-based detection with freeze-based baseline.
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
# 1. Graph Construction & Data Generation (from MVP)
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
# 2. Graph LMS (per-node, normalized)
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
# 3. Online Detection via Coefficient Drift
# ===========================================================================

def online_detect(V, L, t_change, K=5, mu=0.01, warmup=50, cusum_k=5.0):
    """Run continuous LMS and detect topology change from coefficient drift.

    Monitors ||Δh(t)||²_F = ||h(t) - h(t-1)||²_F (Frobenius norm squared).
    CUSUM triggers when drift exceeds pre-change baseline + k·σ.

    Returns:
      detection_time, drift_sequence, residual_sequence, cusum_sequence
    """
    T = len(V)
    glms = GraphLMS(L, K=K, mu=mu)
    residuals = np.zeros(T)
    drift = np.zeros(T)        # ||h(t) - h(t-1)||²
    h_prev = glms.h.copy()

    for t in range(T):
        _, residuals[t] = glms.update(V[t])
        drift[t] = np.sum((glms.h - h_prev) ** 2)
        h_prev = glms.h.copy()

    # CUSUM on drift (using warmup period as baseline)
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


# ===========================================================================
# 4. Freeze-Based Baseline (for comparison)
# ===========================================================================

def freeze_detect(V, L, t_change, train_end, K=5, mu=0.01, cusum_k=5.0):
    """Freeze-based detection: train on first 80%, freeze, detect on residuals."""
    T = len(V)
    glms = GraphLMS(L, K=K, mu=mu)
    residuals = np.zeros(T)

    for t in range(train_end):
        _, residuals[t] = glms.update(V[t])
    h_frozen = glms.h.copy()
    for t in range(train_end, T):
        yh = glms.filter(V[t], h_frozen)
        residuals[t] = float(np.dot(V[t] - yh, V[t] - yh))

    # CUSUM on residuals (post-freeze)
    baseline = residuals[train_end:t_change]
    mu0, sigma0 = np.mean(baseline), np.std(baseline)
    threshold = cusum_k * sigma0
    cusum = np.zeros(T); S = 0.0; dt = None
    for t in range(T):
        S = max(0.0, S + (residuals[t] - mu0))
        cusum[t] = S
        if S > threshold and dt is None and t >= t_change:
            dt = t
    return dt, residuals, cusum, threshold


# ===========================================================================
# 5. Comparison & Evaluation
# ===========================================================================

def compare_online_vs_freeze(T=300, t_change=150, n_ties=5, load_std=0.2,
                              noise_snr_db=25.0, K=5, mu=0.01, seed=42):
    rng = np.random.default_rng(seed)
    train_end = int(t_change * 0.8)
    warmup = 50

    # Build networks
    net1 = pn.case33bw(); pp.runpp(net1, numba=False)
    _, L = build_graph_from_net(net1)
    net2 = pn.case33bw()
    oi = net2.line.index[net2.line["in_service"] == False].tolist()
    for idx in oi[:n_ties]:
        net2.line.at[idx, "in_service"] = True
    pp.runpp(net2, numba=False)

    # Generate data
    V_pre = generate_samples(net1, t_change, rng, load_std, noise_snr_db)
    V_post = generate_samples(net2, T - t_change, rng, load_std, noise_snr_db)
    V = np.vstack([V_pre, V_post])

    # ---- Online (drift-based) ----
    t0 = time.time()
    dt_on, drift, res_on, cusum_on, th_on, mu_d, sig_d = \
        online_detect(V, L, t_change, K=K, mu=mu, warmup=warmup, cusum_k=5.0)
    t_on = time.time() - t0

    # ---- Freeze-based (baseline) ----
    t0 = time.time()
    dt_fz, res_fz, cusum_fz, th_fz = \
        freeze_detect(V, L, t_change, train_end, K=K, mu=mu, cusum_k=5.0)
    t_fz = time.time() - t0

    # Metrics
    def m_drift(drift, t_change):
        pre = drift[warmup:t_change]
        post = drift[t_change:min(t_change+50, T)]
        return {
            "pre_mean": np.mean(pre), "pre_std": np.std(pre),
            "post_mean": np.mean(post), "post_std": np.std(post),
            "ratio": np.mean(post) / max(np.mean(pre), 1e-12),
            "snr": (np.mean(post) - np.mean(pre)) / max(np.std(pre), 1e-12),
        }

    def m_res(res, t_change, valid_start=0):
        pre = res[max(valid_start, 50):t_change]
        post = res[t_change:min(t_change+50, T)]
        return {
            "pre_mean": np.mean(pre), "pre_std": np.std(pre),
            "post_mean": np.mean(post), "post_std": np.std(post),
            "ratio": np.mean(post) / max(np.mean(pre), 1e-12),
            "snr": (np.mean(post) - np.mean(pre)) / max(np.std(pre), 1e-12),
        }

    online_drift_metrics = m_drift(drift, t_change)
    online_res_metrics = m_res(res_on, t_change, warmup)
    freeze_res_metrics = m_res(res_fz, t_change, train_end)

    result = {
        "T": T, "t_change": t_change, "K": K, "mu": mu,
        "online": {
            "drift": drift, "residuals": res_on, "cusum": cusum_on,
            "threshold": th_on, "detection_time": dt_on,
            "delay": dt_on - t_change if dt_on else None,
            "drift_metrics": online_drift_metrics,
            "residual_metrics": online_res_metrics,
            "time_s": t_on,
        },
        "freeze": {
            "residuals": res_fz, "cusum": cusum_fz,
            "threshold": th_fz, "detection_time": dt_fz,
            "delay": dt_fz - t_change if dt_fz else None,
            "residual_metrics": freeze_res_metrics,
            "time_s": t_fz,
        },
        "train_end": train_end, "warmup": warmup,
    }
    return result


# ===========================================================================
# 6. Visualization
# ===========================================================================

def plot_online_comparison(result, save_path="mvp_online_detection.png"):
    T = result["T"]; tc = result["t_change"]
    te = result["train_end"]; wu = result["warmup"]

    on = result["online"]; fz = result["freeze"]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # Panel 1: Coefficient drift ||Δh||²
    ax = axes[0, 0]
    ax.plot(range(T), on["drift"], "b-", linewidth=0.5, alpha=0.7)
    ax.axvline(tc, color="red", linestyle="--", linewidth=2, label=f"Change t={tc}")
    pre_d = on["drift_metrics"]["pre_mean"]
    ax.axhline(pre_d, color="blue", linestyle="--", alpha=0.5, label=f"Baseline μ={pre_d:.4f}")
    ax.set_xlabel("Sample t"); ax.set_ylabel(r"$\|\Delta h(t)\|^2_F$")
    ax.set_title("Online: Coefficient Drift Rate")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)

    # Panel 2: CUSUM on drift
    ax = axes[0, 1]
    ax.plot(range(T), on["cusum"], "g-", linewidth=1.0)
    ax.axhline(on["threshold"], color="red", linestyle="--", linewidth=1.5,
               label=f"Th={on['threshold']:.2e}")
    ax.axvline(tc, color="red", linestyle=":", linewidth=1.5)
    if on["detection_time"]:
        ax.axvline(on["detection_time"], color="orange", linestyle="--",
                   linewidth=1.5, label=f"Detect t={on['detection_time']}")
        ax.set_title(f"Online CUSUM (delay={on['delay']} samples)")
    else:
        ax.set_title("Online CUSUM (not detected)")
    ax.set_xlabel("Sample t"); ax.legend(fontsize=7); ax.grid(alpha=0.3)

    # Panel 3: Residual (online continuous LMS)
    ax = axes[0, 2]
    ax.plot(range(T), on["residuals"], "b-", linewidth=0.5, alpha=0.7)
    ax.axvline(tc, color="red", linestyle="--", linewidth=2)
    ax.set_xlabel("Sample t"); ax.set_ylabel(r"$\|e\|^2$")
    ax.set_title("Online: LMS Residual (continuous)")
    ax.grid(alpha=0.3)

    # Panel 4: Freeze-based residual
    ax = axes[1, 0]
    ax.plot(range(T), fz["residuals"], "r-", linewidth=0.5, alpha=0.7)
    ax.axvline(tc, color="red", linestyle="--", linewidth=2)
    ax.axvline(te, color="green", linestyle=":", linewidth=1.5, label=f"Freeze t={te}")
    ax.set_xlabel("Sample t"); ax.set_ylabel(r"$\|e\|^2$")
    ax.set_title("Freeze-Based: LMS Residual")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)

    # Panel 5: Freeze-based CUSUM
    ax = axes[1, 1]
    ax.plot(range(T), fz["cusum"], "r-", linewidth=1.0)
    ax.axhline(fz["threshold"], color="red", linestyle="--", linewidth=1.5)
    ax.axvline(tc, color="red", linestyle=":", linewidth=1.5)
    if fz["detection_time"]:
        ax.axvline(fz["detection_time"], color="orange", linestyle="--",
                   linewidth=1.5, label=f"Detect t={fz['detection_time']}")
    ax.set_xlabel("Sample t")
    ax.set_title(f"Freeze CUSUM (delay={fz['delay']} samples)")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)

    # Panel 6: Summary
    ax = axes[1, 2]; ax.axis("off")
    om = on["drift_metrics"]; fm = fz["residual_metrics"]
    lines = [
        "Online vs Freeze Detection Comparison",
        "",
        f"Network: 33-bus, K={result['K']}, μ={result['mu']}",
        f"Change: 5 ties closed, t_change={tc}",
        "",
        f"{'Metric':>25s}  {'Online':>10s}  {'Freeze':>10s}",
        f"{'─'*25}  {'─'*10}  {'─'*10}",
        f"{'Pre-change signal μ':>25s}  {om['pre_mean']:>10.5f}  {fm['pre_mean']:>10.5f}",
        f"{'Post-change signal μ':>25s}  {om['post_mean']:>10.5f}  {fm['post_mean']:>10.5f}",
        f"{'Ratio (post/pre)':>25s}  {om['ratio']:>10.2f}x  {fm['ratio']:>10.2f}x",
        f"{'Detection SNR':>25s}  {om['snr']:>10.2f}σ  {fm['snr']:>10.2f}σ",
        f"{'Detection delay':>25s}  {str(on['delay']):>10s}  {str(fz['delay']):>10s}",
        f"{'Compute time':>25s}  {on['time_s']:>9.3f}s  {fz['time_s']:>9.3f}s",
        "",
        "Online: monitors ||Δh||² → CUSUM on coefficient drift",
        "Freeze: trains 80%, freezes, CUSUM on residual",
    ]
    ax.text(0.05, 0.95, "\n".join(lines), transform=ax.transAxes,
            fontsize=8, verticalalignment="top", fontfamily="monospace")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Figure saved to {save_path}")


# ===========================================================================
# 7. Main
# ===========================================================================

def main():
    print("=" * 60)
    print("Online Adaptive Graph LMS — Topology Change Detection")
    print("=" * 60)

    T, t_change = 300, 150
    K, mu = 5, 0.01
    seed = 42

    # ---- Generate data ONCE ----
    print(f"\n[1/3] Generating dataset...")
    rng = np.random.default_rng(seed)
    net1 = pn.case33bw(); pp.runpp(net1, numba=False)
    _, L = build_graph_from_net(net1)
    net2 = pn.case33bw()
    oi = net2.line.index[net2.line["in_service"] == False].tolist()
    for idx in oi[:5]: net2.line.at[idx, "in_service"] = True
    pp.runpp(net2, numba=False)
    V_pre = generate_samples(net1, t_change, rng, load_std=0.2, noise_snr_db=25)
    V_post = generate_samples(net2, T - t_change, rng, load_std=0.2, noise_snr_db=25)
    V = np.vstack([V_pre, V_post])

    warmup, train_end = 50, int(t_change * 0.8)

    # ---- Online (drift-based) ----
    print(f"\n[2/3] Running online vs freeze detection...")
    t0 = time.time()
    dt_on, drift, res_on, cusum_on, th_on, mu_d, sig_d = \
        online_detect(V, L, t_change, K=K, mu=mu, warmup=warmup, cusum_k=5.0)
    t_on = time.time() - t0

    t0 = time.time()
    dt_fz, res_fz, cusum_fz, th_fz = \
        freeze_detect(V, L, t_change, train_end, K=K, mu=mu, cusum_k=5.0)
    t_fz = time.time() - t0

    # ---- μ sweep (reuse data, just change LMS) ----
    print(f"\n[3/3] Online detection μ sweep...")
    print(f"{'μ':>8s}  {'drift pre':>10s}  {'drift post':>10s}  "
          f"{'ratio':>8s}  {'SNR':>8s}  {'delay':>8s}")
    for mu_val in [0.005, 0.01, 0.02, 0.05]:
        dt, dft, _, _, _, _, _ = online_detect(V, L, t_change, K=K, mu=mu_val,
                                                  warmup=warmup, cusum_k=5.0)
        pre = dft[warmup:t_change]; post = dft[t_change:t_change+50]
        rat = np.mean(post) / max(np.mean(pre), 1e-12)
        sd = (np.mean(post) - np.mean(pre)) / max(np.std(pre), 1e-12)
        dl = dt - t_change if dt else "--"
        print(f"{mu_val:>8.3f}  {np.mean(pre):>10.5f}  {np.mean(post):>10.5f}  "
              f"{rat:>8.2f}  {sd:>8.2f}  {str(dl):>8s}")

    # ---- Results table ----
    dr_pre = np.mean(drift[warmup:t_change])
    dr_post = np.mean(drift[t_change:t_change+50])
    dr_ratio = dr_post / max(dr_pre, 1e-12)
    dr_snr = (dr_post - dr_pre) / max(np.std(drift[warmup:t_change]), 1e-12)
    fz_pre = np.mean(res_fz[train_end:t_change])
    fz_post = np.mean(res_fz[t_change:t_change+50])
    fz_ratio = fz_post / max(fz_pre, 1e-12)
    fz_snr = (fz_post - fz_pre) / max(np.std(res_fz[train_end:t_change]), 1e-12)

    print(f"\n{'':>30s}  {'Online (drift)':>16s}  {'Freeze (residual)':>18s}")
    print(f"  {'Pre-change μ':>28s}  {dr_pre:>16.5f}  {fz_pre:>18.5f}")
    print(f"  {'Post-change μ':>28s}  {dr_post:>16.5f}  {fz_post:>18.5f}")
    print(f"  {'Ratio (post/pre)':>28s}  {dr_ratio:>15.2f}x  {fz_ratio:>17.2f}x")
    print(f"  {'Detection SNR':>28s}  {dr_snr:>15.2f}σ  {fz_snr:>17.2f}σ")
    print(f"  {'Detection delay':>28s}  {str(dt_on - t_change if dt_on else '--'):>16s}  "
          f"{str(dt_fz - t_change if dt_fz else '--'):>18s}")
    print(f"  {'Compute time':>28s}  {t_on:>15.3f}s  {t_fz:>17.3f}s")

    # ---- Plot ----
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    ax = axes[0, 0]
    ax.plot(drift, "b-", linewidth=0.5, alpha=0.7)
    ax.axvline(t_change, color="red", linestyle="--", linewidth=2)
    ax.axhline(dr_pre, color="blue", linestyle="--", alpha=0.5)
    ax.set_xlabel("Sample t"); ax.set_ylabel(r"$\|\Delta h(t)\|^2_F$")
    ax.set_title("Online: Coefficient Drift Rate"); ax.grid(alpha=0.3)

    ax = axes[0, 1]
    ax.plot(cusum_on, "g-", linewidth=1.0)
    ax.axhline(th_on, color="red", linestyle="--", linewidth=1.5)
    ax.axvline(t_change, color="red", linestyle=":", linewidth=1.5)
    if dt_on:
        ax.axvline(dt_on, color="orange", linestyle="--", linewidth=1.5,
                   label=f"Detect t={dt_on}")
        ax.set_title(f"Online CUSUM (delay={dt_on - t_change})")
    else:
        ax.set_title("Online CUSUM (not detected)")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)

    ax = axes[0, 2]
    ax.plot(res_on, "b-", linewidth=0.5, alpha=0.7)
    ax.axvline(t_change, color="red", linestyle="--", linewidth=2)
    ax.set_xlabel("Sample t"); ax.set_ylabel(r"$\|e\|^2$")
    ax.set_title("Online: LMS Residual (continuous)"); ax.grid(alpha=0.3)

    ax = axes[1, 0]
    ax.plot(res_fz, "r-", linewidth=0.5, alpha=0.7)
    ax.axvline(t_change, color="red", linestyle="--", linewidth=2)
    ax.axvline(train_end, color="green", linestyle=":", linewidth=1.5)
    ax.set_xlabel("Sample t"); ax.set_ylabel(r"$\|e\|^2$")
    ax.set_title("Freeze: LMS Residual"); ax.grid(alpha=0.3)

    ax = axes[1, 1]
    ax.plot(cusum_fz, "r-", linewidth=1.0)
    ax.axhline(th_fz, color="red", linestyle="--", linewidth=1.5)
    ax.axvline(t_change, color="red", linestyle=":", linewidth=1.5)
    if dt_fz:
        ax.axvline(dt_fz, color="orange", linestyle="--", linewidth=1.5,
                   label=f"Detect t={dt_fz}")
    ax.set_xlabel("Sample t"); ax.set_title(f"Freeze CUSUM (delay={dt_fz - t_change if dt_fz else '--'})")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)

    ax = axes[1, 2]; ax.axis("off")
    lines = [
        "Online vs Freeze Detection Comparison",
        "",
        f"Network: 33-bus, K={K}, μ={mu}",
        "Change: 5 ties closed",
        "",
        f"{'Metric':>25s}  {'Online':>10s}  {'Freeze':>10s}",
        f"{'─'*25}  {'─'*10}  {'─'*10}",
        f"{'Pre-change μ':>25s}  {dr_pre:>10.5f}  {fz_pre:>10.5f}",
        f"{'Post-change μ':>25s}  {dr_post:>10.5f}  {fz_post:>10.5f}",
        f"{'Ratio (post/pre)':>25s}  {dr_ratio:>10.2f}x  {fz_ratio:>10.2f}x",
        f"{'Detection SNR':>25s}  {dr_snr:>10.2f}σ  {fz_snr:>10.2f}σ",
        f"{'Detection delay':>25s}  {str(dt_on - t_change if dt_on else '--'):>10s}  "
        f"{str(dt_fz - t_change if dt_fz else '--'):>10s}",
        "",
        "Online: CUSUM on ||Δh||² (coefficient drift)",
        "Freeze: CUSUM on ||e||² (frozen-filter residual)",
    ]
    ax.text(0.05, 0.95, "\n".join(lines), transform=ax.transAxes,
            fontsize=8, verticalalignment="top", fontfamily="monospace")

    plt.tight_layout()
    plt.savefig("mvp_online_detection.svg", dpi=150, bbox_inches="tight")
    plt.savefig("mvp_online_detection.png", dpi=150, bbox_inches="tight")
    print(f"\nFigure saved to mvp_online_detection.png")
    print("=" * 60)


if __name__ == "__main__":
    main()
