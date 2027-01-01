"""Test 2: error of the most frequent outcome as the number of control qubits grows."""
from common import *
TAU, SHOTS, MS = 0.6, 10000, list(range(3, 11))
U = unitary(H8, TAU); err = np.zeros((len(MS), 8)); off = np.zeros_like(err); rows = []
for a, m in enumerate(MS):
    N = 2 ** m
    for j in range(8):
        c = sample(V8[:, j], U, m, SHOTS, seed=1000 * m + j); l = int(c.argmax()); x = pu.energy_to_phase(E8[j], TAU) * N
        err[a, j] = abs(pu.phase_to_energy(l / N, TAU, HI8) - E8[j]); off[a, j] = x - round(x)
        rows.append(dict(m=m, j=j, l_peak=l, l_nearest=int(round(x)) % N, error=err[a, j], offset=off[a, j], P=c.max() / SHOTS))
half = np.array([np.pi / (2 ** m * TAU) for m in MS])
fig, ax = plt.subplots(figsize=(4.6, 3.1))
ax.plot(MS, half, color=ORANGE, lw=1.8, label="half a step, $\\Delta E/2$")
ax.plot(MS, err, "o", color=BLUE, ms=4, mec="white", mew=.5)
ax.plot([], [], "o", color=BLUE, ms=4, label="eigenstates")
ax.plot(MS, err.mean(1), color=INK, lw=1.3, ls="--", label="mean over the eigenstates")
ax.set_yscale("log"); ax.set_xticks(MS); ax.set_xlabel("Control qubits $m$"); ax.set_ylabel("Error on the energy (arbitrary units)"); ax.grid()
ax.legend(frameon=False, loc="lower left"); save(fig, "fig_8x8_resolution")
json.dump(dict(tau=TAU, shots=SHOTS, rows=rows), open(OUT / "e2.json", "w"), indent=1)
for a, m in enumerate(MS): print(m, "mezzo passo %.5f" % half[a], "max %.5f" % err[a].max(), "media %.5f" % err[a].mean(), "media/passo %.2f" % (err[a].mean() / half[a] / 2), "fuori", [(j, round(off[a, j], 3)) for j in range(8) if err[a, j] > half[a]])
print("picco != vicino:", [(r["m"], r["j"], round(r["offset"], 3)) for r in rows if r["l_peak"] != r["l_nearest"]])
print("stato 0:", np.round(err[:, 0], 5)); print("stato 7:", np.round(err[:, 7], 5))
