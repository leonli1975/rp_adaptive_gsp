"""
SC Provincial Grid — Real BPA Data Topology Change Detection

Parses BPA/PSASP format power grid data, builds a Graph Laplacian from
real line/transformer admittances, generates signals, and runs detection.
"""

import numpy as np
from scipy import sparse
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import time, sys, networkx as nx
sys.path.insert(0, "/home/lgc/rp_adaptive_gsp")

plt.rcParams.update({
    'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
    'figure.titlesize': 8
})


# ===========================================================================
# BPA Parser
# ===========================================================================

def parse_impedance(rest_bytes):
    """Parse BPA impedance data string, handling joined .R.XXX format."""
    rest = rest_bytes.decode("ascii", errors="ignore")
    nums = []
    for tok in rest.split():
        if tok.startswith('.'):
            parts = tok.split('.')
            for i in range(1, len(parts)):
                if parts[i]:
                    try: nums.append(float('.' + parts[i]))
                    except ValueError: pass
        else:
            try: nums.append(float(tok))
            except ValueError: pass
    return nums


def parse_bpa(filepath):
    """Parse BPA .dat file, return buses, edges, bus list, name-to-id map."""
    with open(filepath, "rb") as f:
        raw = f.read()
    lines = raw.split(b"\n")

    # Parse B cards (buses)
    bus_list = []
    bus_kv = []
    for line in lines:
        if line.startswith(b"B ") and len(line) >= 14:
            name = line[6:14].decode("gb18030").strip()
            if name and name not in bus_list:
                bus_list.append(name)
                try:
                    kv = float(line[14:20].decode("ascii", errors="ignore").strip()
                               .rstrip('FLDs').rstrip('ABCDEFGH'))
                except: kv = 0.0
                bus_kv.append(kv)

    name_to_id = {n: i for i, n in enumerate(bus_list)}
    N = len(bus_list)

    # Parse L cards (lines)
    L_edges = []
    for line in lines:
        if not line.startswith(b"L ") or len(line) < 32: continue
        fn = line[6:14].decode("gb18030").strip()
        tn = line[19:27].decode("gb18030").strip()
        if fn in name_to_id and tn in name_to_id:
            nums = parse_impedance(line[31:])
            if len(nums) >= 3:
                R, X = nums[1], nums[2]
                if abs(R)+abs(X) > 1e-15 and R < 100 and X < 100:
                    L_edges.append((name_to_id[fn], name_to_id[tn], R, X))

    # Parse T cards (transformers)
    T_edges = []
    for line in lines:
        if not line.startswith(b"T ") or len(line) < 32: continue
        fn = line[6:14].decode("gb18030").strip()
        tn = line[19:27].decode("gb18030").strip()
        if fn in name_to_id and tn in name_to_id:
            nums = parse_impedance(line[31:])
            if len(nums) >= 3:
                R, X = nums[1], nums[2]
                if abs(R)+abs(X) > 1e-15 and R < 100 and X < 100:
                    T_edges.append((name_to_id[fn], name_to_id[tn], R, X))

    return bus_list, bus_kv, name_to_id, L_edges, T_edges


# ===========================================================================
# Graph Construction
# ===========================================================================

def build_graph(N, L_edges, T_edges):
    """Build weighted adjacency and norm Laplacian from edge lists."""
    row, col, data = [], [], []
    for u, v, R, X in L_edges + T_edges:
        Z = np.sqrt(R**2 + X**2)
        w = 1.0 / max(Z, 1e-15)
        row.extend([u,v]); col.extend([v,u]); data.extend([w,w])
    W = csr_matrix((data, (row, col)), shape=(N, N))
    deg = np.array(W.sum(axis=1)).flatten()
    deg = np.where(deg > 0, deg, 1.0)
    L = sparse.eye(N) - sparse.diags(1.0/np.sqrt(deg)) @ W @ sparse.diags(1.0/np.sqrt(deg))
    return W, L


def extract_largest_component(W, L, N):
    """Extract the largest connected component."""
    n_comp, labels = connected_components(W, directed=False)
    largest = np.argmax(np.bincount(labels))
    mask = labels == largest
    idx = np.where(mask)[0]
    idx_map = {old: new for new, old in enumerate(idx)}
    Nc = len(idx)

    Wc = W[mask][:, mask]
    deg = np.array(Wc.sum(axis=1)).flatten()
    deg = np.where(deg > 0, deg, 1.0)
    Lc = sparse.eye(Nc) - sparse.diags(1.0/np.sqrt(deg)) @ Wc @ sparse.diags(1.0/np.sqrt(deg))

    # Build networkx graph for topology change
    G = nx.Graph()
    Wc_coo = Wc.tocoo()
    for u, v, w in zip(Wc_coo.row, Wc_coo.col, Wc_coo.data):
        if u < v and w > 0:
            G.add_edge(int(u), int(v), weight=float(w))

    return Wc, Lc, G, Nc, n_comp


# ===========================================================================
# Signals & Detection
# ===========================================================================

def generate_diffusion_signals(S, n_samples, rng, steps=5, snr_db=30):
    N = S.shape[0]
    V = np.zeros((n_samples, N))
    for t in range(n_samples):
        y = rng.normal(0, 1, N)
        for _ in range(steps): y = S @ y
        y -= y.mean(); V[t] = y
    sp = np.mean(V**2)
    ns = np.sqrt(max(sp, 1e-8) / (10**(snr_db/10)))
    V += rng.normal(0, ns, V.shape)
    V -= V.mean(axis=1, keepdims=True)
    return V


def topology_change(G, n_remove_pct=0.02, seed=42):
    rng = np.random.default_rng(seed)
    Gp = G.copy()
    existing = list(Gp.edges())
    rng.shuffle(existing)
    n_remove = max(5, int(len(existing) * n_remove_pct))
    removed = 0
    for u, v in existing:
        if removed >= n_remove: break
        Gp.remove_edge(u, v)
        if nx.is_connected(Gp): removed += 1
        else: Gp.add_edge(u, v)

    N = Gp.number_of_nodes()
    row, col, data = [], [], []
    for u, v in Gp.edges():
        w = Gp[u][v].get("weight", 1.0)
        row.extend([u,v]); col.extend([v,u]); data.extend([w,w])
    Wp = csr_matrix((data, (row, col)), shape=(N, N))
    deg = np.array(Wp.sum(axis=1)).flatten()
    deg = np.where(deg > 0, deg, 1.0)
    Lp = sparse.eye(N) - sparse.diags(1.0/np.sqrt(deg)) @ Wp @ sparse.diags(1.0/np.sqrt(deg))
    return Lp, Gp, removed


class GraphLMS:
    def __init__(self, L, K=5, mu=0.01):
        self.N = L.shape[0]; self.K = K; self.mu = mu
        self.S = sparse.eye(self.N, format="csr") - L
        self.h = np.zeros((K, self.N))
        self._Sp = [sparse.eye(self.N, format="csr")]
        for _ in range(1, K): self._Sp.append(self._Sp[-1] @ self.S)

    def filter(self, y, h=None):
        if h is None: h = self.h
        yh = np.zeros(self.N)
        for k in range(1, self.K): yh += h[k] * (self._Sp[k] @ y)
        return yh

    def update(self, y):
        shifted = []; ip = np.zeros(self.N)
        for k in range(1, self.K):
            sk = self._Sp[k] @ y; shifted.append(sk); ip += sk**2
        ip = 1e-4 + ip/max(self.K-1, 1)
        yh = np.zeros(self.N)
        for ki, k in enumerate(range(1, self.K)): yh += self.h[k] * shifted[ki]
        e = y - yh; step = self.mu/ip
        for ki, k in enumerate(range(1, self.K)): self.h[k] += step*e*shifted[ki]
        return yh, float(np.dot(e, e))


# ===========================================================================
# Main
# ===========================================================================

def main():
    print("=" * 60)
    print("SC Provincial Grid — Real Data Topology Detection")
    print("=" * 60)

    # Parse
    print("\n[1/5] Parsing BPA data...")
    t0 = time.time()
    bus_list, bus_kv, name_to_id, L_edges, T_edges = parse_bpa(
        "/home/lgc/rp_adaptive_gsp/scdata/SC_dat.dat")
    N_raw = len(bus_list)
    print(f"  Buses: {N_raw}  Lines: {len(L_edges)}  Transformers: {len(T_edges)}")
    print(f"  Parse time: {time.time()-t0:.1f}s")

    # Build graph
    print(f"\n[2/5] Building graph...")
    W, L = build_graph(N_raw, L_edges, T_edges)
    Wc, Lc, G, N, n_comp = extract_largest_component(W, L, N_raw)
    print(f"  Components: {n_comp}, Largest: {N}/{N_raw} ({100*N/N_raw:.1f}%)")
    print(f"  Edges in component: {G.number_of_edges()}")

    # Topology change
    print(f"\n[3/5] Topology change (2% edge removal)...")
    L_post, G_post, removed = topology_change(G, n_remove_pct=0.02, seed=42)
    print(f"  Removed: {removed}/{G.number_of_edges()} edges")

    # Signals
    print(f"\n[4/5] Generating signals...")
    T, t_change = 200, 100
    train_end = int(t_change*0.8)
    K, mu = 5, 0.01
    S_pre = sparse.eye(N, format="csr") - Lc
    S_post = sparse.eye(N, format="csr") - L_post

    rng = np.random.default_rng(42)
    V_pre = generate_diffusion_signals(S_pre, t_change, rng, steps=5, snr_db=30)
    V_post = generate_diffusion_signals(S_post, T-t_change, rng, steps=5, snr_db=30)
    V = np.vstack([V_pre, V_post])

    # Detection
    print(f"\n[5/5] Graph LMS detection (K={K}, μ={mu})...")
    t0 = time.time()
    lms = GraphLMS(Lc, K=K, mu=mu)
    for t in range(train_end): lms.update(V[t])
    h = lms.h.copy()
    train_t = time.time() - t0

    t0 = time.time()
    rn = np.zeros(T)
    for t in range(train_end, T):
        yh = lms.filter(V[t], h)
        e2 = float(np.dot(V[t]-yh, V[t]-yh))
        rn[t] = e2 / max(np.dot(V[t], V[t]), 1e-12)
    det_t = time.time() - t0

    pre = np.mean(rn[train_end:t_change])
    post = np.mean(rn[t_change:t_change+30])
    pre_s = np.std(rn[train_end:t_change])
    ratio = post / max(pre, 1e-12)
    snr = (post - pre) / max(pre_s, 1e-12)

    print(f"\n{'='*60}")
    print(f"Results: N={N} real SC grid nodes")
    print(f"{'='*60}")
    print(f"  Pre norm:  {pre:.6f}")
    print(f"  Post norm: {post:.6f}")
    print(f"  Ratio:     {ratio:.2f}x")
    print(f"  SNR:       {snr:.2f}σ")
    print(f"  Train:     {train_t:.2f}s  Detect: {det_t:.2f}s")
    print(f"  /sample:   {det_t/(T-train_end)*1000:.2f}ms")
    print(f"  50Hz:      {'✓' if det_t/(T-train_end)*1000 < 20 else '✗'}")

    # Comparison
    print(f"\n  Cross-System:")
    for s, n, r, sd in [("IEEE 33",33,13.55,44.82),("IEEE 123",128,5.98,29.72),
                          ("Synth 8500",8500,1.62,26.78),("SC Grid",N,ratio,snr)]:
        print(f"    {s:<15s} N={n:>5d}  {r:.1f}x  {sd:.1f}σ")

    # Plot
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    ax = axes[0]
    ax.plot(np.arange(train_end,T), rn[train_end:], "b-", lw=0.4, alpha=0.7)
    ax.axvline(t_change, color="red", ls="--", lw=1.5)
    ax.set_xlabel("Sample"); ax.set_ylabel(r"$\|e\|^2/\|y\|^2$")
    ax.set_title(f"SC Grid ({ratio:.1f}x, {snr:.1f}σ)"); ax.grid(alpha=0.3)

    ax = axes[1]
    sys_names = ["IEEE 33","IEEE 123","Synth 8500","SC Grid"]
    sys_snrs = [44.82, 29.72, 26.78, snr]
    sys_colors = ["#1565C0","#2E7D32","#E65100","#C62828"]
    ax.bar(range(4), sys_snrs, color=sys_colors)
    ax.set_xticks(range(4)); ax.set_xticklabels(sys_names, fontsize=7)
    ax.set_ylabel("Detection SNR (σ)"); ax.set_title("Cross-System SNR")
    ax.grid(axis="y", alpha=0.3)
    for i, v in enumerate(sys_snrs):
        ax.text(i, v+0.5, f"{v:.1f}σ", ha="center", fontsize=7)

    ax = axes[2]; ax.axis("off")
    lines = [
        "SC Provincial Grid",
        f"Real BPA data: {N} connected nodes",
        f"Edges: {G.number_of_edges()} (L+T)",
        f"Removed: {removed} (2%)",
        f"Voltage: 10-525 kV",
        f"",
        f"Detection: {ratio:.1f}x, {snr:.1f}σ",
        f"Time: {det_t/(T-train_end)*1000:.1f}ms/sample",
        f"50Hz: {'✓' if snr>1 else '✗'}",
    ]
    ax.text(0.05, 0.98, "\n".join(lines), transform=ax.transAxes,
            fontsize=8, va="top", fontfamily="monospace",
            bbox=dict(boxstyle="round", fc="#FFEBEE", ec="#C62828"))

    plt.tight_layout()
    plt.savefig("mvp_scgrid_results.png", dpi=150, bbox_inches="tight")
    plt.savefig("mvp_scgrid_results.svg", bbox_inches="tight")
    print(f"\nFigure saved")


if __name__ == "__main__":
    main()
