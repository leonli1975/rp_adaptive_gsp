"""
Money Figure: Why Normalized Residual Matters

Generates the key paper figure showing:
  (a) Raw residual FAILS: decreases after topology change (0.16x)
  (b) Normalized residual WORKS: increases after topology change (5.98x)
  (c) Signal power change explains the discrepancy (94 → 2.5, 38x drop)
  (d) Ablation: detection SNR vs signal power ratio for norm vs raw

Runs on real IEEE 123-bus data.
"""

import sys; sys.path.insert(0, "/home/lgc/rp_adaptive_gsp")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from copy import deepcopy
import pandapower as pp
from mvp_glms_topology_detection import GraphLMS
from mvp_real_ieee123 import build_graph_from_net, generate_samples
from ieee123_data import build_ieee123_network

# Style
plt.rcParams.update({
    "text.usetex": True,                # 启用 LaTeX 渲染
    "font.family": "serif",             # 使用 Computer Modern 等标准衬线字体
    "font.serif": ["Computer Modern"],  # 明确指定，与 LaTeX 正文一致
    "pgf.texsystem": "pdflatex",        # 指定使用 pdfLaTeX(默认就是，可省略)
    # 以下优化使导出的 PDF 更干净
    #"font.weight": "bold",  # 设置全局字体为粗体
    "pgf.rcfonts": False,               # 不使用 Matplotlib 的默认字体，完全听从 LaTeX
    "pdf.fonttype": 42,                 # 确保输出 Type 42 (TrueType) 字体，兼容性好
    "font.size": 20,           # 基础字体
    "axes.labelsize": 20,      # 坐标轴标签
    "axes.titlesize": 22,      # 坐标轴标题
    "xtick.labelsize": 20,     # X轴刻度
    "ytick.labelsize": 20,     # Y轴刻度
    "legend.fontsize": 20,     # 图例
    "figure.titlesize": 24,    # 图形标题（fig.suptitle）    
    })

# Build networks
print("Building IEEE 123 networks...")
net_before, net_after, _, _ = build_ieee123_network()
N = net_before.bus.shape[0]
_, L = build_graph_from_net(net_before)

# Generate data at SNR=30dB (clearest case)
T, t_change = 300, 150
train_end = int(t_change * 0.8)
K, mu = 5, 0.01

rng = np.random.default_rng(42)
V_pre = generate_samples(net_before, t_change, rng, load_std=0.1, noise_snr_db=30)
V_post = generate_samples(net_after, T - t_change, rng, load_std=0.1, noise_snr_db=30)
V = np.vstack([V_pre, V_post])

# Train LMS
glms = GraphLMS(L, K=K, mu=mu)
for t in range(train_end):
    glms.update(V[t])
h_frozen = glms.h.copy()

# Compute raw and normalized residuals
res_raw = np.zeros(T)
res_norm = np.zeros(T)
sig_pow = np.zeros(T)
for t in range(train_end, T):
    yh = glms.filter(V[t], h_frozen)
    e2 = float(np.dot(V[t] - yh, V[t] - yh))
    sy2 = max(np.dot(V[t], V[t]), 1e-12)
    res_raw[t] = e2
    res_norm[t] = e2 / sy2
    sig_pow[t] = sy2

# Fill pre-train_end with mean baseline
baseline_raw = np.mean(res_raw[train_end:t_change])
baseline_norm = np.mean(res_norm[train_end:t_change])
baseline_sig = np.mean(sig_pow[train_end:t_change])
res_raw[:train_end] = baseline_raw
res_norm[:train_end] = baseline_norm
sig_pow[:train_end] = baseline_sig

# Metrics
pre_raw = np.mean(res_raw[train_end:t_change])
post_raw = np.mean(res_raw[t_change:t_change+50])
pre_norm = np.mean(res_norm[train_end:t_change])
post_norm = np.mean(res_norm[t_change:t_change+50])
pre_sig = np.mean(sig_pow[train_end:t_change])
post_sig = np.mean(sig_pow[t_change:t_change+50])

ratio_raw = post_raw / max(pre_raw, 1e-12)
ratio_norm = post_norm / max(pre_norm, 1e-12)
ratio_sig = post_sig / max(pre_sig, 1e-12)

print(f"Raw residual:     {pre_raw:.4f} → {post_raw:.4f}  ratio={ratio_raw:.2f}x")
print(f"Normalized res:   {pre_norm:.4f} → {post_norm:.4f}  ratio={ratio_norm:.2f}x")
print(f"Signal power:     {pre_sig:.1f} → {post_sig:.1f}  ratio={ratio_sig:.3f}x")

# ============================================================
# Figure: Money Figure — Raw vs Normalized Residual
# ============================================================
fig = plt.figure(figsize=(28, 10))
gs = fig.add_gridspec(2, 3, hspace=0.35, wspace=0.35)

# ---- (a) Raw Residual ----
ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(res_raw, "r-", linewidth=0.4, alpha=0.8)
ax1.axvline(t_change, color="black", linestyle="--", linewidth=2, label=f"t_c={t_change}")
ax1.axvline(train_end, color="green", linestyle=":", linewidth=1.5, label=f"freeze t={train_end}")
ax1.axhline(pre_raw, color="red", linestyle="--", alpha=0.4, linewidth=1)
ax1.axhline(post_raw, color="red", linestyle="--", alpha=0.4, linewidth=1,
             xmin=t_change/T, xmax=1.0)
ax1.set_xlabel("Sample t"); ax1.set_ylabel(r"$\|\mathbf{e}(t)\|^2$")
ax1.set_title(f"(a) Raw Residual (FAILS)\npre={pre_raw:.3f} → post={post_raw:.3f}  ratio={ratio_raw:.2f}x  → DECREASES!")
ax1.legend(); ax1.grid(alpha=0.2)
# Annotate
ax1.annotate(f"Pre: {pre_raw:.3f}", xy=(t_change-70, pre_raw*1.2),  color="red")
ax1.annotate(f"Post: {post_raw:.3f}", xy=(t_change+10, post_raw*1.1), color="red")
ax1.annotate("DECREASES\n(WRONG)", xy=(t_change, (pre_raw+post_raw)/2),
             ha="center", fontweight="bold", color="red",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

# ---- (b) Signal Power ----
ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(sig_pow, "purple", linewidth=0.4, alpha=0.8)
ax2.axvline(t_change, color="black", linestyle="--", linewidth=2)
ax2.set_xlabel("Sample t"); ax2.set_ylabel(r"$\|\mathbf{y}(t)\|^2$")
ax2.set_title(f"(b) Signal Power (root cause)\npre={pre_sig:.1f} → post={post_sig:.1f}  ratio={ratio_sig:.3f}x  → HUGE DROP!")
ax2.grid(alpha=0.2)
ax2.annotate(rf"38$\times$ drop!", xy=(t_change, (pre_sig+post_sig)/2),
             ha="center", fontweight="bold", color="purple",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

# ---- (c) Normalized Residual ----
ax3 = fig.add_subplot(gs[0, 2])
ax3.plot(res_norm, "b-", linewidth=0.4, alpha=0.8)
ax3.axvline(t_change, color="black", linestyle="--", linewidth=2)
ax3.axhline(pre_norm, color="blue", linestyle="--", alpha=0.4, linewidth=1)
ax3.axhline(post_norm, color="blue", linestyle="--", alpha=0.4, linewidth=1,
             xmin=t_change/T, xmax=1.0)
ax3.set_xlabel("Sample t"); ax3.set_ylabel(r"$\|\mathbf{e}(t)\|^2 / \|\mathbf{y}(t)\|^2$")
ax3.set_title(f"(c) Normalized Residual (WORKS)\npre={pre_norm:.4f} → post={post_norm:.4f}  ratio={ratio_norm:.2f}x  → INCREASES!")
ax3.legend(); ax3.grid(alpha=0.2)
ax3.annotate(f"Pre: {pre_norm:.4f}", xy=(t_change-70, pre_norm*1.5), color="blue")
ax3.annotate(f"Post: {post_norm:.4f}", xy=(t_change+10, post_norm*1.1),  color="blue")
ax3.annotate("INCREASES\n(CORRECT)", xy=(t_change, (pre_norm+post_norm)/2),
             ha="center", fontweight="bold", color="blue",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

# ---- (d) Ablation: SNR vs signal power ratio ----
ax4 = fig.add_subplot(gs[1, 0])
# Sweep: artificially scale post-change signal
scale_factors = np.logspace(-1.5, 0, 15)
snr_raw_list = []; snr_norm_list = []
for sf in scale_factors:
    res_raw_test = np.concatenate([
        res_raw[train_end:t_change],
        res_raw[t_change:t_change+50] * sf**2  # residual scales with signal^2
    ])
    res_norm_test = np.concatenate([
        res_norm[train_end:t_change],
        res_norm[t_change:t_change+50]  # normalized — unchanged!
    ])
    pre_m = np.mean(res_raw_test[:t_change-train_end])
    post_m = np.mean(res_raw_test[t_change-train_end:])
    pre_s = np.std(res_raw_test[:t_change-train_end])
    snr_raw_list.append((post_m - pre_m) / max(pre_s, 1e-12))
    pre_m = np.mean(res_norm_test[:t_change-train_end])
    post_m = np.mean(res_norm_test[t_change-train_end:])
    pre_s = np.std(res_norm_test[:t_change-train_end])
    snr_norm_list.append((post_m - pre_m) / max(pre_s, 1e-12))

ax4.semilogx(scale_factors, snr_raw_list, "ro-", linewidth=2, markersize=4,
             label="Raw residual")
ax4.axhline(snr_norm_list[0], color="blue", linestyle="--", linewidth=2,
             label="Normalized\n"+rf" (const = {snr_norm_list[0]:.1f}$\sigma$)")
ax4.axhline(0, color="black", linewidth=0.5)
ax4.set_xlabel(r"Post-change signal scaling factor $\alpha$"); ax4.set_ylabel(r"Detection SNR ($\sigma$)")
ax4.set_title("(d) Ablation: SNR vs Signal Magnitude\nNormalized is invariant to "+r"$\alpha$, raw flips sign",fontsize=18)
ax4.legend(); ax4.grid(alpha=0.2)
ax4.text(0.05, -5,r"Raw SNR less than 0: detection FAILS", color="red")
ax4.text(0.05,5,r"Raw SNR great than  0: detection WORKS",  color="green")
ax4.set_ylim(-10, 35)

# ---- (e) Cross-system comparison: when does normalization matter? ----
ax5 = fig.add_subplot(gs[1, 1])

# IEEE 33: raw works (small signal power change)
sp_ratio_33 = 0.38   # from 33-bus results
raw_snr_33 = 4.12
norm_snr_33 = 44.82  # from centralized norm results
# IEEE 123: raw fails (large signal power change)
sp_ratio_123 = 0.026
raw_snr_123 = -4.07
norm_snr_123 = 29.72

systems = ["IEEE 33-bus"+r"(0.38$\times$)", "IEEE 123-bus"+r"(0.026$\times$)"]
x = np.arange(2); width = 0.35
bars1 = ax5.bar(x - width/2, [raw_snr_33, raw_snr_123], width,
                color=["#43A047", "#E53935"], label="Raw residual", alpha=0.8)
bars2 = ax5.bar(x + width/2, [norm_snr_33, norm_snr_123], width,
                color=["#1565C0", "#1565C0"], label="Normalized residual", alpha=0.8)
ax5.set_xticks(x); ax5.set_xticklabels(systems)
ax5.set_ylabel(r"Detection SNR ($\sigma$)"); ax5.set_title("(e) When Normalization Matters")
ax5.legend(); ax5.grid(axis="y", alpha=0.2)
# Annotate
for bar, val in zip(bars1, [raw_snr_33, raw_snr_123]):
    ax5.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1, rf"{val:.1f}$\sigma$",
             ha="center")
for bar, val in zip(bars2, [norm_snr_33, norm_snr_123]):
    ax5.text(bar.get_x()+bar.get_width()/2, bar.get_height()+1, rf"{val:.1f}$\sigma$",
             ha="center", fontweight="bold")
ax5.axhline(0, color="black", linewidth=0.5)
ax5.annotate("Raw works\n(small sig change)", xy=(0, 10), ha="center")
ax5.annotate("Raw FAILS\n(large sig change)", xy=(1, 10), ha="center")
ax5.set_ylim(-5, 50)
# ---- (f) Theoretical explanation box ----
ax6 = fig.add_subplot(gs[1, 2])
ax6.axis("off")

theory_text = (
    "Why Normalized Residual Works\n"
    "=============================\n"
    "Graph LMS prediction error:" + r"$e(t) = y(t) - \hat{H}(S) y(t)$"
    "\n"
    "If topology unchanged but signal"
    r"scales by $\alpha$:"
    "\n"
    r"$y \rightarrow \alpha y  \Rightarrow  e \rightarrow \alpha e$"
    "\n"
    r"  $\Rightarrow \left \| e \right \|^2 \rightarrow \alpha^2 \left \| e \right \|^2  (scales!)$"
    "\n"
    r"  $\Rightarrow  \left \| e \right \|^2/\left \| y \right \|^2 \rightarrow$ const  (invariant!)"
    "\n"
    "If topology changes:"
    r"filter $\hat{H}_0$ trained on graph $G_0$"
    "\n"
    r"  $\Rightarrow  \hat{H}_0(S_1) \ne \hat{H}_1(S_1)$  (mismatch)"
    "\n"
    r"  $\Rightarrow  \left \| e \right \|^2/\left \| y \right \|^2$ increases"
    "\n"
    "Key insight:\n"
    r"Normalization removes $\alpha$-dependence."
    "\n"
    r"Residual change $\leftarrow$ topology only."
    "\n"
    f"Observed (IEEE 123):"
    rf"  $\left \| y \right \|^2: {pre_sig:.0f} \rightarrow {post_sig:.0f} ({ratio_sig:.3f}\times)$"
    "\n"
    rf" raw $\left \| e \right \|^2: {pre_raw:.3f} \rightarrow {post_raw:.3f} ({ratio_raw:.2f}\times)$"
    "\n"
    rf"  norm $\left \| e \right \|^2/\left \| y \right \|^2: {pre_norm:.4f} \rightarrow {post_norm:.4f} ({ratio_norm:.2f}\times)$"
)
ax6.text(-0.1, 1.1, theory_text, transform=ax6.transAxes,fontsize=18,
         verticalalignment="top", fontfamily="monospace",
         bbox=dict(boxstyle="round,pad=0.3", facecolor="#E3F2FD",
                   edgecolor="#1565C0", alpha=0.5))

# Title
fig.suptitle("Why Normalized Residual is Essential: IEEE 123-Bus Case Study",
             fontweight="bold", y=0.99)

plt.savefig("mvp_money_figure.png", dpi=300, bbox_inches="tight",
            facecolor="white")
plt.savefig("mvp_money_figure.pdf", dpi=300, bbox_inches="tight",backend='pgf',
            facecolor="white")
#plt.savefig("/home/lgc/rp_adaptive_gsp/mvp_money_figure.svg", bbox_inches="tight",
#            facecolor="white")
print(f"\nMoney figure saved to mvp_money_figure.png")
