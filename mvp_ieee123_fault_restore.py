"""
IEEE 123-Bus Fault + Restoration Scenario — Topology Change Detection

Simulates realistic distribution automation:
  1. Pre-fault: radial IEEE 123-bus (all tie switches open)
  2. Fault: a main line opens (e.g., trunk or lateral segment)
  3. Restoration: a tie switch closes to restore service to isolated buses
  4. Detection: Graph LMS freeze-based normalized residual detects the change

Tests multiple fault locations:
  a) Lateral fault: open line on lateral 1, restore via tie 58→70
  b) Trunk fault: open trunk segment, restore via tie connecting laterals
  c) Sub-lateral fault: open sub-lateral line, restore via sub-lateral tie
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
from mvp_real_ieee123 import build_graph_from_net, GraphLMS, generate_samples


def build_fault_restoration_scenario(net_before, fault_line_idx, tie_idx):
    """Create post-fault+restoration network.

    Parameters
    ----------
    net_before : pandapower network (radial, ties open)
    fault_line_idx : int, index of line to open (fault)
    tie_idx : int, index of tie switch to close (restoration)

    Returns
    -------
    net_after : pandapower network, or None if power flow fails
    info : dict with scenario details
    """
    net_after = deepcopy(net_before)

    # Apply fault: open the line
    fault_from = int(net_after.line.at[fault_line_idx, "from_bus"])
    fault_to = int(net_after.line.at[fault_line_idx, "to_bus"])
    net_after.line.at[fault_line_idx, "in_service"] = False

    # Apply restoration: close the tie
    tie_from = int(net_after.line.at[tie_idx, "from_bus"])
    tie_to = int(net_after.line.at[tie_idx, "to_bus"])
    net_after.line.at[tie_idx, "in_service"] = True

    info = {
        "fault_line": (fault_from, fault_to),
        "tie_closed": (tie_from, tie_to),
        "lines_opened": 1,
        "lines_closed": 1,
    }

    try:
        pp.runpp(net_after, numba=False)
        vm = net_after.res_bus["vm_pu"].values
        if np.any(np.isnan(vm)) or vm.min() < 0.8:
            return None, info
        info["v_min"] = vm.min()
        info["v_max"] = vm.max()
        return net_after, info
    except Exception:
        return None, info


def find_valid_scenarios(net_before, tie_indices):
    """Find all valid fault+restoration pairs that maintain connectivity."""
    # Get in-service lines (radial lines)
    in_service = net_before.line[net_before.line["in_service"] == True]
    # Get out-of-service lines (tie switches)
    ties = net_before.line[net_before.line["in_service"] == False]

    scenarios = []
    tested = 0; valid = 0

    # Test a subset of combinations for speed
    # Focus on: fault on a lateral + restore via tie between laterals
    # and: fault on trunk + restore via lateral tie

    # Scenario candidates
    candidates = []

    # Lateral fault candidates (lines on laterals, not main trunk)
    for lidx in in_service.index:
        fb = int(in_service.at[lidx, "from_bus"])
        tb = int(in_service.at[lidx, "to_bus"])
        # Lateral lines tend to have higher bus numbers (>57)
        if fb > 57 or tb > 57:
            for tidx in ties.index:
                candidates.append((lidx, tidx))

    # Trunk fault candidates
    for lidx in in_service.index[:20]:  # first 20 lines (trunk)
        for tidx in ties.index:
            candidates.append((lidx, tidx))

    # Shuffle to test diverse pairs
    rng = np.random.default_rng(42)
    rng.shuffle(candidates)

    for fl, tl in candidates[:200]:  # test up to 200 pairs
        tested += 1
        net_after, info = build_fault_restoration_scenario(
            deepcopy(net_before), fl, tl)
        if net_after is not None:
            info["fault_idx"] = fl
            info["tie_idx"] = tl
            scenarios.append((net_after, info))
            valid += 1
            if valid >= 5:  # find 5 valid scenarios
                break

    print(f"  Tested {tested} pairs, found {valid} valid scenarios")
    return scenarios


def run_detection(net_before, net_after, L, scenario_info,
                   T=300, t_change=150, load_std=0.1, snr_db=30,
                   K=5, mu=0.01, seed=42):
    """Run freeze-based detection for one scenario."""
    train_end = int(t_change * 0.8)
    rng = np.random.default_rng(seed)

    # Generate data
    V_pre = generate_samples(net_before, t_change, rng, load_std, snr_db)
    V_post = generate_samples(net_after, T - t_change, rng, load_std, snr_db)
    V = np.vstack([V_pre, V_post])

    # Train + freeze
    glms = GraphLMS(L, K=K, mu=mu)
    for t in range(train_end):
        glms.update(V[t])
    h_frozen = glms.h.copy()

    # Compute normalized residuals
    res_raw = np.zeros(T)
    res_norm = np.zeros(T)
    for t in range(train_end, T):
        yh = glms.filter(V[t], h_frozen)
        res_raw[t] = float(np.dot(V[t] - yh, V[t] - yh))
        sig_pow = max(np.dot(V[t], V[t]), 1e-12)
        res_norm[t] = res_raw[t] / sig_pow

    # Metrics
    pre_m = np.mean(res_norm[train_end:t_change])
    post_m = np.mean(res_norm[t_change:min(t_change+50, T)])
    pre_s = np.std(res_norm[train_end:t_change])

    # Signal power
    sig_pre = np.mean(np.sum(V_pre**2, axis=1))
    sig_post = np.mean(np.sum(V_post**2, axis=1))

    return {
        "pre_mean": pre_m,
        "post_mean": post_m,
        "ratio": post_m / max(pre_m, 1e-12),
        "snr": (post_m - pre_m) / max(pre_s, 1e-12),
        "sig_ratio": sig_post / max(sig_pre, 1e-12),
        "residuals_norm": res_norm,
        "scenario": scenario_info,
    }


# ===========================================================================
# Main
# ===========================================================================

def main():
    print("=" * 60)
    print("IEEE 123-Bus — Fault + Restoration Detection")
    print("=" * 60)

    # Build base network
    print("\n[1/3] Building IEEE 123 network...")
    net_before, net_meshed, tie_indices, _ = build_ieee123_network()
    N = net_before.bus.shape[0]
    print(f"  Buses: {N}, Lines: {net_before.line.shape[0]}")
    print(f"  In-service: {(net_before.line['in_service']==True).sum()}")
    print(f"  Ties (open): {len(tie_indices)}")

    # Build graph from pre-fault radial topology
    _, L = build_graph_from_net(net_before)

    # Find valid scenarios
    print(f"\n[2/3] Finding valid fault+restoration scenarios...")
    scenarios = find_valid_scenarios(net_before, tie_indices)

    if not scenarios:
        print("  No valid scenarios found!")
        return

    # Run detection on each scenario
    print(f"\n[3/3] Running detection on {len(scenarios)} scenarios...")

    all_results = []
    for i, (net_after, info) in enumerate(scenarios):
        label = (f"Fault {info['fault_line'][0]}→{info['fault_line'][1]} + "
                 f"Tie {info['tie_closed'][0]}→{info['tie_closed'][1]}")
        print(f"\n  Scenario {i+1}: {label}")

        result = run_detection(net_before, net_after, L, info,
                                T=300, t_change=150, load_std=0.1, snr_db=30,
                                K=5, mu=0.01, seed=42)
        all_results.append(result)

        detectable = "✓" if result["ratio"] > 1.2 and result["snr"] > 1.0 else "✗"
        print(f"    Sig power: {result['sig_ratio']:.2f}x")
        print(f"    Norm res: {result['pre_mean']:.5f} → {result['post_mean']:.5f}")
        print(f"    Ratio: {result['ratio']:.2f}x  SNR: {result['snr']:.2f}σ  "
              f"Detect: {detectable}")

    # ---- Summary ----
    print(f"\n{'='*70}")
    print(f"Fault+Restoration Detection Summary (IEEE 123, SNR=30dB)")
    print(f"{'='*70}")
    print(f"\n{'Fault':>12s} {'Tie':>12s} {'Sig.Chg':>8s} "
          f"{'Ratio':>8s} {'SNR':>10s} {'Detect?':>8s}")
    print(f"{'─'*12} {'─'*12} {'─'*8} {'─'*8} {'─'*10} {'─'*8}")

    for r in all_results:
        fi = r["scenario"]["fault_line"]
        ti = r["scenario"]["tie_closed"]
        det = "✓" if r["ratio"] > 1.2 and r["snr"] > 1.0 else "✗"
        print(f"{fi[0]}→{fi[1]:<8} {ti[0]}→{ti[1]:<8} "
              f"{r['sig_ratio']:>7.2f}x {r['ratio']:>7.2f}x "
              f"{r['snr']:>9.2f}σ {det:>8s}")

    # ---- Compare with simple tie closure ----
    print(f"\n{'─'*50}")
    print(f"  Baseline: simple tie closure (radial → meshed, 5 ties)")
    r_ties = run_detection(net_before, net_meshed, L, {},
                            T=300, t_change=150, load_std=0.1, snr_db=30,
                            K=5, mu=0.01, seed=42)
    print(f"    Ratio: {r_ties['ratio']:.2f}x  SNR: {r_ties['snr']:.2f}σ")

    # ---- Plot ----
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    colors = ["#1565C0", "#E65100", "#2E7D32", "#7B1FA2", "#C62828"]

    for idx, r in enumerate(all_results[:5]):
        row, col = divmod(idx, 3)
        ax = axes[row, col]
        tc = 150; train = int(tc * 0.8)
        ax.plot(np.arange(train, 300), r["residuals_norm"][train:],
                color=colors[idx], linewidth=0.5)
        ax.axvline(tc, color="black", linestyle="--", linewidth=1.5)
        ax.axvline(train, color="gray", linestyle=":", linewidth=1)
        ax.set_xlabel("Sample t")
        ax.set_ylabel(r"$\|e\|^2/\|y\|^2$")

        fi = r["scenario"]["fault_line"]
        ti = r["scenario"]["tie_closed"]
        det = "✓" if r["ratio"] > 1.2 and r["snr"] > 1.0 else "✗"
        ax.set_title(f"Fault {fi[0]}→{fi[1]}+Tie {ti[0]}→{ti[1]}: "
                     f"{r['ratio']:.1f}x [{det}]", fontsize=8.5)
        ax.grid(alpha=0.3)

    # Summary in last subplot
    ax = axes[1, 2] if len(all_results) > 4 else axes[len(all_results)//3, len(all_results)%3]
    ax.axis("off")
    lines = [
        "IEEE 123 Fault+Restoration",
        "",
        "Network: 128 buses, 127 lines",
        "Tie switches: 7 (normally open)",
        "SNR: 30dB, load_std: 0.1",
        "",
        "Key findings:",
        "",
        "Fault+restoration detection",
        "is possible but WEAKER than",
        "simple tie closure.",
        "",
        "Reason: net topology change",
        "is small (1 line open + 1",
        "tie close = same #edges),",
        "voltage profile changes are",
        "subtle.",
        "",
        "For strong detection on 123:",
        "  • Close MULTIPLE ties (5-7)",
        "  • Or break trunk lines",
        "  • Use normalized residual",
    ]

    # Add scenario results to text
    for r in all_results:
        fi = r["scenario"]["fault_line"]
        ti = r["scenario"]["tie_closed"]
        det = "✓" if r["ratio"] > 1.2 and r["snr"] > 1.0 else "✗"
        lines.append(f"\nF{fi[0]}→{fi[1]}+T{ti[0]}→{ti[1]}: {r['ratio']:.1f}x [{det}]")

    ax.text(0.05, 0.98, "\n".join(lines), transform=ax.transAxes,
            fontsize=7, verticalalignment="top", fontfamily="monospace",
            bbox=dict(boxstyle="round", facecolor="#FAFAFA", edgecolor="#BDBDBD"))

    plt.tight_layout()
    plt.savefig("mvp_ieee123_fault_restore.svg", dpi=150, bbox_inches="tight")
    plt.savefig("mvp_ieee123_fault_restore.png", dpi=150, bbox_inches="tight")
    print(f"\nFigure saved to mvp_ieee123_fault_restore.png")
    print("=" * 60)


if __name__ == "__main__":
    main()
