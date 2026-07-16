"""
IEEE 13-Bus Three-Phase Unbalanced Test Feeder

Standard IEEE PES distribution test feeder with per-phase line impedances,
unbalanced loads, and mixed phase configurations.

Reference: Kersting, W.H., "Radial Distribution Test Feeders"
IEEE Trans. Power Systems, 1991.

Key features:
  - 13 buses (mix of 3-phase, 2-phase, 1-phase)
  - 4.16 kV base, 1 MVA base
  - Overhead ACSR and underground CN conductors
  - Voltage regulator at substation
  - Shunt capacitor banks
  - Spot + distributed unbalanced loads

This module:
  1. Constructs the full per-phase impedance data from standard conductor tables
  2. Runs simplified power flow to generate 3-phase voltage signals
  3. Builds a 3-phase graph for Graph LMS detection
"""

import numpy as np
from numpy.linalg import solve

# ===========================================================================
# IEEE 13-Bus Line Data (from standard specification)
# ===========================================================================

# Bus coordinates / configuration
# Phase presence: 1=phase A, 2=phase B, 4=phase C (bitmap)
PHASE_A = 1; PHASE_B = 2; PHASE_C = 4; PHASE_ABC = 7

def build_ieee13_data():
    """Return the IEEE 13-bus feeder data.

    Returns:
        buses: list of (bus_id, phase_bitmap, nominal_kV)
        lines: list of (from_bus, to_bus, length_ft, config_id)
        loads: list of (bus_id, phase, kW, kVAr)
        caps: list of (bus_id, phase, kVAr)
        configs: dict of config_id -> per-phase impedance (R, X) per mile
    """

    # ---- Conductor configurations (Ω/mile, per phase) ----
    # Format: (R_A, X_A, R_B, X_B, R_C, X_C) for self-impedance
    # + mutual coupling between phases (simplified)
    configs = {
        # 601: 3-phase overhead, 556,500 26/7 ACSR
        "601": {
            "phases": [PHASE_A, PHASE_B, PHASE_C],
            "R": np.array([0.3465, 0.3375, 0.3414]),  # Ω/mile
            "X": np.array([0.4704, 0.4529, 0.4655]),  # Ω/mile
        },
        # 602: 3-phase overhead, 4/0 ACSR
        "602": {
            "phases": [PHASE_A, PHASE_B, PHASE_C],
            "R": np.array([0.7525, 0.7475, 0.7436]),
            "X": np.array([0.5178, 0.5002, 0.5130]),
        },
        # 603: 2-phase overhead, 1/0 ACSR (phases B, C)
        "603": {
            "phases": [PHASE_B, PHASE_C],
            "R": np.array([1.3294, 1.3294]),
            "X": np.array([0.5880, 0.5880]),
        },
        # 604: 2-phase overhead, 1/0 ACSR (phases A, C)
        "604": {
            "phases": [PHASE_A, PHASE_C],
            "R": np.array([1.3238, 1.3294]),
            "X": np.array([0.5857, 0.5880]),
        },
        # 605: 1-phase overhead, 1/0 ACSR (phase C)
        "605": {
            "phases": [PHASE_C],
            "R": np.array([1.3294]),
            "X": np.array([0.5880]),
        },
        # 606: 3-phase underground, 250 kcmil CN cable
        "606": {
            "phases": [PHASE_A, PHASE_B, PHASE_C],
            "R": np.array([0.5560, 0.5448, 0.5551]),
            "X": np.array([0.1753, 0.1543, 0.1661]),
        },
        # 607: 3-phase underground, 1/0 CN cable
        "607": {
            "phases": [PHASE_A, PHASE_B, PHASE_C],
            "R": np.array([0.9738, 0.9634, 0.9742]),
            "X": np.array([0.1825, 0.1617, 0.1720]),
        },
    }

    # ---- Bus data (bus_id, phase_bitmap) ----
    buses = [
        (650, PHASE_ABC),   # Source / substation
        (632, PHASE_ABC),   # Main feeder
        (633, PHASE_ABC),   # 3-phase lateral
        (634, PHASE_A | PHASE_C),  # 2-phase (A, C)
        (671, PHASE_ABC),   # Main feeder
        (645, PHASE_B),     # 1-phase lateral (B)
        (646, PHASE_B | PHASE_C),  # 2-phase (B, C)
        (680, PHASE_ABC),   # Main feeder end
        (684, PHASE_A | PHASE_C),  # 2-phase (A, C)
        (611, PHASE_C),     # 1-phase (C)
        (652, PHASE_A),     # 1-phase (A)
        (692, PHASE_ABC),   # Regulated 3-phase
        (675, PHASE_ABC),   # 3-phase lateral
    ]

    # ---- Line data (from, to, length_ft, config_id) ----
    lines = [
        (650, 632, 2000, "601"),   # Substation to main
        (632, 671, 2000, "601"),   # Main trunk
        (671, 680, 1000, "601"),   # Main trunk to end
        (671, 692, 0, "601"),      # Zero-length (regulator)
        (692, 675, 500, "606"),    # Underground lateral
        (632, 633, 500, "602"),    # 3-phase lateral
        (632, 645, 800, "603"),    # 2-phase (B,C) lateral
        (645, 646, 300, "603"),    # 2-phase (B,C) extension
        (684, 611, 300, "605"),    # 1-phase (C) lateral
        (684, 652, 800, "605"),    # 1-phase (A) lateral
        (671, 684, 300, "604"),    # 2-phase (A,C) lateral
    ]

    # ---- Load data (bus_id, phase, kW, kVAr) ----
    loads = [
        # Spot loads
        (634, PHASE_A, 160, 110),
        (634, PHASE_C, 120, 90),
        (645, PHASE_B, 170, 125),
        (646, PHASE_B | PHASE_C, 230, 132),  # 2-phase
        (652, PHASE_A, 128, 86),
        (671, PHASE_ABC, 1155, 660),  # 3-phase
        (675, PHASE_A, 485, 190),
        (675, PHASE_B, 68, 60),
        (675, PHASE_C, 290, 212),
        (611, PHASE_C, 170, 80),
        # Distributed load
        (632, PHASE_ABC, 215, 132),   # distributed at bus 632-671
        (671, PHASE_ABC, 215, 132),
    ]

    # ---- Capacitor data (bus_id, phase, kVAr) ----
    caps = [
        (675, PHASE_ABC, 200),   # 3-phase 200 kVAr
        (611, PHASE_C, 100),     # 1-phase 100 kVAr
    ]

    return buses, lines, loads, caps, configs


# ===========================================================================
# Simplified Three-Phase Linear Power Flow
# ===========================================================================

def build_3phase_admittance(buses, lines, configs):
    """Build three-phase admittance matrix.

    Returns:
        Ybus: (N_ph × N_ph) complex admittance matrix
        bus_ph_map: dict (bus_id, phase_char) -> index
        N_ph: total number of phase-nodes
    """
    phase_to_char = {PHASE_A: 'A', PHASE_B: 'B', PHASE_C: 'C'}
    phase_to_idx = {PHASE_A: 0, PHASE_B: 1, PHASE_C: 2}

    # Map each (bus, phase) to a global index
    bus_ph_map = {}
    idx = 0
    for bus_id, phases in buses:
        for ph in [PHASE_A, PHASE_B, PHASE_C]:
            if phases & ph:
                bus_ph_map[(bus_id, phase_to_char[ph])] = idx
                idx += 1
    N_ph = idx

    # Build admittance matrix
    Y = np.zeros((N_ph, N_ph), dtype=complex)
    Zbase = 4.16**2 / 1.0  # ohms at 1 MVA base

    for from_bus, to_bus, length_ft, config_id in lines:
        config = configs[config_id]
        miles = length_ft / 5280.0
        phases = config["phases"]

        for pi, ph in enumerate(phases):
            ph_char = phase_to_char[ph]
            if (from_bus, ph_char) not in bus_ph_map:
                continue
            if (to_bus, ph_char) not in bus_ph_map:
                continue

            i = bus_ph_map[(from_bus, ph_char)]
            j = bus_ph_map[(to_bus, ph_char)]

            R = config["R"][pi] * miles
            X = config["X"][pi] * miles
            Z = complex(R, X)
            if abs(Z) > 1e-12:
                y = 1.0 / Z
                Y[i, i] += y
                Y[j, j] += y
                Y[i, j] -= y
                Y[j, i] -= y

    return Y, bus_ph_map, N_ph


def run_linear_powerflow(Ybus, bus_ph_map, buses, loads, caps, source_bus=650):
    """Simplified linear power flow for three-phase distribution.

    Uses current injection method: V = Y⁻¹ I.
    Loads treated as constant impedance for simplicity.
    """
    N = Ybus.shape[0]
    phase_to_char = {PHASE_A: 'A', PHASE_B: 'B', PHASE_C: 'C'}

    # Source voltage
    V_source = 1.05  # per unit

    # Build current injection vector
    I = np.zeros(N, dtype=complex)

    # Add loads as current injections (simplified)
    for bus_id, phase_mask, kW, kVAr in loads:
        S = complex(kW / 1000.0, kVAr / 1000.0)  # MVA
        n_phases = bin(phase_mask).count('1')
        S_per_phase = S / max(n_phases, 1)
        for ph in [PHASE_A, PHASE_B, PHASE_C]:
            if phase_mask & ph:
                ph_char = phase_to_char[ph]
                if (bus_id, ph_char) in bus_ph_map:
                    idx = bus_ph_map[(bus_id, ph_char)]
                    # Simplified: I_inj = conj(S_per_phase) at V=1.0∠0
                    I[idx] = np.conj(S_per_phase)

    # Add capacitor injections (negative reactive load)
    for bus_id, phase_mask, kVAr in caps:
        Q = complex(0, kVAr / 1000.0)  # capacitive = positive Q injected
        n_phases = bin(phase_mask).count('1')
        Q_per_phase = Q / n_phases
        for ph in [PHASE_A, PHASE_B, PHASE_C]:
            if phase_mask & ph:
                ph_char = phase_to_char[ph]
                if (bus_id, ph_char) in bus_ph_map:
                    idx = bus_ph_map[(bus_id, ph_char)]
                    I[idx] -= np.conj(Q_per_phase)

    # Find source bus indices
    source_indices = []
    for ph_char in ['A', 'B', 'C']:
        if (source_bus, ph_char) in bus_ph_map:
            source_indices.append(bus_ph_map[(source_bus, ph_char)])

    # Remove source buses from Ybus, solve for remaining
    other = [i for i in range(N) if i not in source_indices]
    Y_red = Ybus[np.ix_(other, other)]
    I_red = I[other] - Ybus[np.ix_(other, source_indices)] @ (
        np.ones(len(source_indices)) * V_source)

    try:
        V_red = solve(Y_red, I_red)
    except np.linalg.LinAlgError:
        # Singular matrix, return flat profile
        V_all = np.ones(N) * V_source
        return V_all, bus_ph_map

    V_all = np.ones(N, dtype=complex) * V_source
    for i, idx in enumerate(other):
        V_all[idx] = V_red[i]

    return V_all, bus_ph_map


# ===========================================================================
# Graph Construction
# ===========================================================================

def build_3phase_graph_from_admittance(Ybus, N_ph):
    """Build normalized graph Laplacian from three-phase admittance matrix."""
    from scipy import sparse

    # Edge weights = |Y_ij|
    Y_abs = np.abs(Ybus)
    # Zero out diagonal
    W = Y_abs.copy()
    np.fill_diagonal(W, 0)
    W_sp = sparse.csr_matrix(W)

    # Normalized Laplacian
    deg = np.array(W_sp.sum(axis=1)).flatten()
    dis = np.where(deg > 0, 1.0 / np.sqrt(deg), 0.0)
    L = sparse.eye(N_ph) - sparse.diags(dis) @ W_sp @ sparse.diags(dis)

    return W_sp, L


# ===========================================================================
# Main: Test the construction
# ===========================================================================

if __name__ == "__main__":
    buses, lines, loads, caps, configs = build_ieee13_data()

    Ybus, bus_ph_map, N_ph = build_3phase_admittance(buses, lines, configs)
    print(f"IEEE 13-bus 3-phase: {N_ph} phase-nodes, {len(bus_ph_map)} entries")
    print(f"Buses with phases:")
    for bus_id, phases in buses:
        ph_list = []
        for p in [PHASE_A, PHASE_B, PHASE_C]:
            if phases & p:
                ph_list.append({PHASE_A:'A',PHASE_B:'B',PHASE_C:'C'}[p])
        print(f"  Bus {bus_id}: {','.join(ph_list)}")

    V, _ = run_linear_powerflow(Ybus, bus_ph_map, buses, loads, caps)
    va = np.angle(V, deg=True)
    vm = np.abs(V)

    print(f"\nVoltage: Vmin={vm.min():.4f} pu, Vmax={vm.max():.4f} pu")
    print(f"Angle: θmin={va.min():.1f}°, θmax={va.max():.1f}°")

    W, L = build_3phase_graph_from_admittance(Ybus, N_ph)
    print(f"Graph: {N_ph} nodes, {W.nnz} edges ({(W.nnz-N_ph)//2} undirected)")
