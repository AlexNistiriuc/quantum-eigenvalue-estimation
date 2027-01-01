# qpe_graph.py

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

MAX_TICK_LABELS = 16


def plot(counts, best_k, n, shots, output_dir, energy=None, total_energy=None):
    """
    Plot QPE results histogram with counts.

    Args:
        counts (array): counts for every outcome l = 0..2^n - 1
        best_k (int): most frequent outcome l (the red bar)
        n (int): number of phase qubits (m in the thesis)
        shots (int): total number of measurements
        output_dir (str): path of the PNG file
        energy (float): energy corresponding to the red bar (phi = l/N)
        total_energy (float): energy + nuc_energy, for molecules
    """
    counts = np.asarray(counts)
    N = 2 ** n
    all_k = np.arange(N)
    phi = best_k / N

    # Figure width grows with the number of outcomes but stays bounded
    fig_width = min(20, max(10, N * 0.6))
    fig, ax = plt.subplots(figsize=(fig_width, 8))

    # Color scheme - highlight the most probable result
    colors = ['#1f77b4'] * N   # Matplotlib blue
    colors[best_k] = '#d62728'  # Matplotlib red

    ax.bar(all_k, counts, color=colors, width=0.85 if N <= 64 else 1.0,
           edgecolor='white' if N <= 64 else 'none', linewidth=1.0, zorder=2, alpha=0.8)

    # Count labels on top of bars: all of them only when they fit
    label_bars = all_k if N <= 32 else [best_k]
    for k in label_bars:
        if counts[k] > 0:
            ax.text(k, counts[k] + shots * 0.01, f"{counts[k]}",
                    ha='center', va='bottom', fontsize=9, fontweight='bold', color='black')

    # x-axis: at most MAX_TICK_LABELS evenly spaced, ordered labels
    step = max(1, int(np.ceil(N / MAX_TICK_LABELS)))
    ticks = all_k[::step]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{k}\n({k / N:.3f})" for k in ticks], fontsize=10)
    ax.set_xlim(-1, N)
    ax.set_xlabel("Measured l  (phase φ = l / 2ⁿ)", fontsize=12, fontweight='bold')

    ax.set_ylabel("Counts", fontsize=12, fontweight='bold')
    ax.yaxis.grid(True, which='major', color='lightgray', linestyle='-', linewidth=0.7, zorder=1)
    ax.set_title(f"Quantum Phase Estimation Results (n={n} qubits)", fontsize=14, fontweight='bold', pad=20)

    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    ax.spines['left'].set_alpha(0.3)
    ax.spines['bottom'].set_alpha(0.3)
    ax.set_facecolor('whitesmoke')
    fig.patch.set_facecolor('white')
    ax.set_ylim(0, max(counts) * 1.25)

    # Information box: always the red bar
    lines = ["Peak (red bar):",
             f"• l = {best_k} / {N}",
             f"• φ = l/N = {phi:.6f}"]
    if energy is not None:
        lines.append(f"• E = {energy:.6f}")
    if total_energy is not None:
        lines.append(f"• E + nuc = {total_energy:.6f}")
    lines += [f"• Counts: {counts[best_k]} / {shots}",
              f"• Precision: 1/2ⁿ = {1 / N:.6f}"]
    ax.text(0.02, 0.98, "\n".join(lines), transform=ax.transAxes, verticalalignment='top', fontsize=11,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="lightsteelblue", alpha=0.8, edgecolor='navy'))

    legend_elements = [
        Patch(facecolor='#1f77b4', alpha=0.8, label='All outcomes'),
        Patch(facecolor='#d62728', alpha=0.8, label=f'Most probable: l={best_k}')
    ]
    ax.legend(handles=legend_elements, loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=2,
              frameon=True, fancybox=True, shadow=True, fontsize=11)

    plt.tight_layout()
    plt.subplots_adjust(bottom=0.2)
    plt.savefig(output_dir, dpi=300 if N <= 64 else 200, bbox_inches='tight', facecolor='white', edgecolor='none')
    plt.close(fig)

    print(f"Plot saved: {output_dir}")
    print('=' * 60)

    return phi
