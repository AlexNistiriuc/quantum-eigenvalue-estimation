"""Test 1: all eigenstates of the 8x8 matrix, m = 5. Does the circuit reproduce P(l)?"""
from common import *
TAU, M, SHOTS = 0.6, 5, 10000
U, N = unitary(H8, TAU), 2 ** M
grid = pu.phase_to_energy(np.arange(N) / N, TAU, HI8); o = np.argsort(grid); dE = 2 * np.pi / (N * TAU)
rows = []; fig, ax = plt.subplots(2, 4, figsize=(6.3, 3.3), sharex=True, sharey=True)
for j, a in enumerate(ax.flat):
    c = sample(V8[:, j], U, M, SHOTS, seed=100 + j); q = theory(E8, V8, V8[:, j], TAU, M); p = c / SHOTS
    l = int(c.argmax()); x = pu.energy_to_phase(E8[j], TAU) * N
    rows.append(dict(j=j, E_exact=E8[j], l_expected=x, offset=x - round(x), l_peak=l, P_theory=q[l], P_measured=p[l],
                     E_peak=pu.phase_to_energy(l / N, TAU, HI8), chi2_p=chi2_p(c, q), seed=100 + j, counts=c.tolist()))
    a.bar(grid[o], q[o], width=.85 * dE, color=BLUE, label="theory $P(\\ell)$")
    a.errorbar(grid[o], p[o], yerr=2 * np.sqrt(q[o] * (1 - q[o]) / SHOTS), fmt="o", ms=2.3, mfc="white", mec=INK, mew=.7, ecolor=INK, lw=.7, label="circuit, 10 000 shots")
    a.axvline(E8[j], color=ORANGE, lw=1, ls="--", label="exact energy", zorder=0)
    a.set_title(f"$j={j}$", loc="left"); a.set_xlim(-.5, 9.6); a.set_ylim(0, 1.08); a.grid(axis="y")
fig.supxlabel("Energy (arbitrary units)", fontsize=9, y=.06); fig.supylabel("Probability", fontsize=9, x=.03)
h, lb = ax.flat[0].get_legend_handles_labels(); fig.legend(h, lb, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, -.045))
fig.tight_layout(rect=(.01, .05, 1, 1)); save(fig, "fig_8x8_eigenstates")
json.dump(dict(tau=TAU, m=M, shots=SHOTS, rows=rows), open(OUT / "e1.json", "w"), indent=1)
for r in rows: print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "counts"}, "err", round(r["E_peak"] - r["E_exact"], 4))
