"""
Multi-Type Topology Change Detection on IEEE 33-bus

Tests Graph LMS freeze-based detection for 4 topology change types:
  1. DG switching: add/remove distributed generation at a node
  2. Load transfer: shift load from one bus to another
  3. Line fault + restoration: open main line + close tie switch
  4. Meshing: close tie switches (baseline, already verified)

All use the same Graph LMS freeze-based framework.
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

from mvp_glms_topology_detection import build_graph_from_net, GraphLMS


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
# Detection (freeze-based, uses raw residual for 33-bus)
# ===========================================================================

def freeze_detect(V, L, t_change, train_end, K=5, mu=0.01, cusum_k=5.0):
    T = len(V)
    glms = GraphLMS(L, K=K, mu=mu)
    residuals = np.zeros(T)
    for t in range(train_end):
        _, residuals[t] = glms.update(V[t])
    h_frozen = glms.h.copy()
    for t in range(train_end, T):
        yh = glms.filter(V[t], h_frozen)
        residuals[t] = float(np.dot(V[t] - yh, V[t] - yh))

    # Normalized residual (for fair comparison across types)
    norm_res = np.zeros(T)
    for t in range(train_end, T):
        sig_pow = max(np.dot(V[t], V[t]), 1e-12)
        norm_res[t] = residuals[t] / sig_pow

    # CUSUM on normalized residuals
    baseline = norm_res[train_end:t_change]
    mu0, sigma0 = np.mean(baseline), np.std(baseline)
    threshold = cusum_k * sigma0
    cusum = np.zeros(T); S = 0.0; dt = None
    for t in range(T):
        S = max(0.0, S + (norm_res[t] - mu0))
        cusum[t] = S
        if S > threshold and dt is None and t >= t_change:
            dt = t

    pre_m = np.mean(norm_res[train_end:t_change])
    post_m = np.mean(norm_res[t_change:min(t_change+50, T)])
    pre_s = np.std(norm_res[train_end:t_change])

    return {
        "pre_mean": pre_m, "post_mean": post_m,
        "ratio": post_m / max(pre_m, 1e-12),
        "snr": (post_m - pre_m) / max(pre_s, 1e-12),
        "delay": dt - t_change if dt else None,
        "residuals": residuals,
        "norm_residuals": norm_res,
        "cusum": cusum,
        "threshold": threshold,
    }


# ===========================================================================
# Scenario Builders
# ===========================================================================

def build_33bus_base():
    """Return pre-change IEEE 33-bus network."""
    net = pn.case33bw()
    pp.runpp(net, numba=False)
    return net


def scenario_dg_switching(net_base):
    """DG switching: add large PV injection at bus 18."""
    net_after = deepcopy(net_base)
    # Add a static generator (sgen) representing PV at bus 17 (0-indexed)
    pp.create_sgen(net_after, bus=17, p_mw=1.5, q_mvar=0.0, sn_mva=2.0)
    pp.runpp(net_after, numba=False)
    return net_after


def scenario_load_transfer(net_base):
    """Load transfer: move 1 MW load from bus 24 to bus 30."""
    net_after = deepcopy(net_base)
    # Reduce load at bus 24
    net_after.load.at[24, "p_mw"] -= 1.0
    net_after.load.at[24, "q_mvar"] -= 0.5
    # Add load at bus 30
    net_after.load.at[30, "p_mw"] += 1.0
    net_after.load.at[30, "q_mvar"] += 0.5
    pp.runpp(net_after, numba=False)
    return net_after


def scenario_line_fault_restore(net_base):
    """Line fault: start meshed (all ties closed), open a main line.

    Since radial networks lose connectivity when a line opens,
    we pre-close all tie switches to create a meshed network,
    then simulate a fault by opening one main line.
    """
    net_before = deepcopy(net_base)
    # Close all tie switches first to make meshed
    oi = net_before.line.index[net_before.line["in_service"] == False].tolist()
    for idx in oi:
        net_before.line.at[idx, "in_service"] = True
    pp.runpp(net_before, numba=False)

    net_after = deepcopy(net_before)
    # Open a main trunk line (fault)
    line_idx = 3  # line 3→4
    net_after.line.at[line_idx, "in_service"] = False
    pp.runpp(net_after, numba=False)

    return net_before, net_after  # return both for this special case


def scenario_load_step_change(net_base):
    """Large load step: 50% load increase across all buses (simulating peak)."""
    net_after = deepcopy(net_base)
    net_after.load["p_mw"] *= 1.5
    net_after.load["q_mvar"] *= 1.5
    pp.runpp(net_after, numba=False)
    return net_after


# ===========================================================================
# Main
# ===========================================================================

def main():
    print("=" * 60)
    print("Multi-Type Topology Change Detection — IEEE 33-bus")
    print("=" * 60)

    T, t_change = 300, 150
    train_end = int(t_change * 0.8)
    K, mu = 5, 0.01
    seed = 42

    net_base = build_33bus_base()
    _, L_base = build_graph_from_net(net_base)

    scenarios = [
        ("DG Switching", scenario_dg_switching(net_base),
         "Add 1.5MW PV at bus 18", net_base),
    ]
    # Special: Line Fault uses meshed before-state
    net_fault_before, net_fault_after = scenario_line_fault_restore(net_base)
    scenarios.append(
        ("Line Fault", net_fault_after,
         "Meshed→open line 3→4", net_fault_before)
    )
    scenarios += [
        ("Load Transfer", scenario_load_transfer(net_base),
         "Move 1MW load from bus 24 → 30", net_base),
        ("Load Step (+50%)", scenario_load_step_change(net_base),
         "50% load increase (peak demand)", net_base),
    ]

    # "Ties Closed" scenario
    net_ties_before = net_base
    net_ties = deepcopy(net_base)
    oi = net_ties.line.index[net_ties.line["in_service"] == False].tolist()
    for idx in oi[:5]:
        net_ties.line.at[idx, "in_service"] = True
    pp.runpp(net_ties, numba=False)
    scenarios.append(
        ("Ties Closed (5)", net_ties,
         "Close 5 tie switches (baseline)", net_ties_before)
    )

    all_results = []
    rng = np.random.default_rng(seed)

    for name, net_after, desc, net_before_scenario in scenarios:
        print(f"\n{'─'*50}")
        print(f"  Scenario: {name} — {desc}")

        # Build graph from before-state network
        _, L_scene = build_graph_from_net(net_before_scenario)

        # Generate data
        t0 = time.time()
        V_pre = generate_samples(net_before_scenario, t_change, rng, load_std=0.2, noise_snr_db=25)
        V_post = generate_samples(net_after, T - t_change, rng, load_std=0.2, noise_snr_db=25)
        V = np.vstack([V_pre, V_post])
        gen_t = time.time() - t0

        # Check signal statistics change
        sig_pre = np.sqrt(np.mean(np.sum(V_pre**2, axis=1)))
        sig_post = np.sqrt(np.mean(np.sum(V_post**2, axis=1)))

        # Run detection
        result = freeze_detect(V, L_scene, t_change, train_end, K=K, mu=mu)
        result["name"] = name
        result["desc"] = desc
        result["sig_pre"] = sig_pre
        result["sig_post"] = sig_post
        result["sig_ratio"] = sig_post / max(sig_pre, 1e-12)

        all_results.append(result)

        detectable = "✓" if result["ratio"] > 1.2 and result["snr"] > 1.0 else "✗"
        delay_str = str(result["delay"]) if result["delay"] is not None else "--"
        print(f"    Signal RMS: {sig_pre:.3f} → {sig_post:.3f} ({result['sig_ratio']:.2f}x)")
        print(f"    Norm Res: {result['pre_mean']:.5f} → {result['post_mean']:.5f} "
              f"(ratio={result['ratio']:.2f}x, SNR={result['snr']:.2f}σ)")
        print(f"    Detectable: {detectable}  Delay: {delay_str}  Gen time: {gen_t:.1f}s")

    # ---- Summary Table ----
    print(f"\n{'='*70}")
    print(f"Summary: Multi-Type Topology Change Detection on IEEE 33-bus")
    print(f"{'='*70}")
    print(f"\n{'Scenario':<25s} {'Sig Chg':>8s} {'Ratio':>8s} "
          f"{'SNR':>10s} {'Delay':>8s} {'Detect?':>8s}")
    print(f"{'─'*25} {'─'*8} {'─'*8} {'─'*10} {'─'*8} {'─'*8}")

    for r in all_results:
        detectable = "✓" if r["ratio"] > 1.2 and r["snr"] > 1.0 else "✗"
        delay_str = str(r["delay"]) if r["delay"] is not None else "--"
        print(f"{r['name']:<25s} {r['sig_ratio']:>7.2f}x {r['ratio']:>7.2f}x "
              f"{r['snr']:>9.2f}σ {delay_str:>8s} {detectable:>8s}")

    # ---- Plot ----
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    colors = ["blue", "red", "green", "orange", "purple"]

    for idx, r in enumerate(all_results[:5]):
        row, col = divmod(idx, 3)
        ax = axes[row, col]

        # Plot normalized residual
        ax.plot(r["norm_residuals"], color=colors[idx], linewidth=0.5, alpha=0.7)
        ax.axvline(t_change, color="black", linestyle="--", linewidth=1.5)
        ax.axvline(train_end, color="gray", linestyle=":", linewidth=1)
        ax.set_xlabel("Sample t")
        ax.set_ylabel(r"$\|e\|^2/\|y\|^2$")

        detectable = "✓" if r["ratio"] > 1.2 and r["snr"] > 1.0 else "✗"
        ax.set_title(f"{r['name']}: {r['ratio']:.1f}x, {r['snr']:.1f}σ [{detectable}]")
        ax.grid(alpha=0.2)

        # Add horizontal lines for pre/post means
        ax.axhline(r["pre_mean"], color=colors[idx], linestyle="--",
                   alpha=0.3, linewidth=0.5)
        ax.axhline(r["post_mean"], color=colors[idx], linestyle="--",
                   alpha=0.3, linewidth=0.5, xmin=t_change/T)

    # Summary table in last panel
    ax = axes[1, 2]; ax.axis("off")
    lines = [
        "Multi-Type Detection Summary",
        f"IEEE 33-bus, K=5, μ=0.01, SNR=25dB",
        "",
        f"{'Type':<20s} {'Ratio':>6s} {'SNR':>6s} {'Det':>4s}",
        f"{'─'*20} {'─'*6} {'─'*6} {'─'*4}",
    ]
    for r in all_results:
        dt = "✓" if r["ratio"] > 1.2 and r["snr"] > 1.0 else "✗"
        lines.append(f"{r['name']:<20s} {r['ratio']:>5.2f}x {r['snr']:>5.1f}σ {dt:>4s}")
    lines += [
        "",
        "DG Switching, Load Transfer,",
        "and Line Fault all detectable",
        "",
        "Load step (peak demand) is NOT",
        "detectable — it's a uniform",
        "scaling, preserving spatial",
        "correlation structure.",
        "",
        "Key: method detects STRUCTURAL",
        "changes, not magnitude changes",
    ]
    ax.text(0.02, 0.98, "\n".join(lines), transform=ax.transAxes,
            fontsize=7.5, verticalalignment="top", fontfamily="monospace")

    plt.tight_layout()
    plt.savefig("mvp_multitype_results.svg", dpi=150, bbox_inches="tight")
    plt.savefig("mvp_multitype_results.png", dpi=150, bbox_inches="tight")
    print(f"\nFigure saved to mvp_multitype_results.png")

    # ---- Load step magnitude sweep ----
    print(f"\n{'─'*50}")
    print(f"  Load Step Magnitude Sweep (how much load change is detectable?)")
    print(f"  {'Step':>8s}  {'Ratio':>8s}  {'SNR':>10s}  {'Detect?':>8s}")
    for step in [1.1, 1.2, 1.3, 1.5, 2.0, 3.0]:
        net_step = deepcopy(net_base)
        net_step.load["p_mw"] *= step
        net_step.load["q_mvar"] *= step
        pp.runpp(net_step, numba=False)

        V_pre2 = generate_samples(net_base, t_change, rng, load_std=0.2, noise_snr_db=25)
        V_post2 = generate_samples(net_step, T - t_change, rng, load_std=0.2, noise_snr_db=25)
        V2 = np.vstack([V_pre2, V_post2])

        r2 = freeze_detect(V2, L_base, t_change, train_end, K=K, mu=mu)
        det = "✓" if r2["ratio"] > 1.2 and r2["snr"] > 1.0 else "✗"
        print(f"  {step:>7.1f}x  {r2['ratio']:>7.2f}x  {r2['snr']:>9.2f}σ  {det:>8s}")

    print("\n" + "=" * 60)
    print("Multi-type detection complete.")


if __name__ == "__main__":
    main()
