"""
Stage 5: chains with retuned forces between rollers.

Stage 4 made rollers clump even without a magnet, and stronger drive did not break
chains. Here two numbers in interactions.py are tuned to the paper's Fig. 2C (8 mT):
  INPLANE  : the in-plane electric dipole seen by neighbours is multiplied by this
  F_SPIN   : extra repulsion at contact at 1.01 V/um, growing as spin rate squared
Both are phenomenological: they are fitted, not derived. Then we check cases that were
not used for tuning: magnet off, and 19.8 mT.

PAPER holds the chained fraction measured from the four Fig. 2C images by detecting
the rollers (one image each, about 50 to 60 rollers, so roughly +-10 points or worse).

Run:  python3 stage5_chain_tuning.py          (several minutes on 10 cores)
      python3 stage5_chain_tuning.py plot     (redraw from saved data)
"""
import os
import sys
import multiprocessing as mp
import numpy as np
import quincke_core as q
import interactions as it
import stage4_many_rollers as s4

HERE = os.path.dirname(os.path.abspath(__file__))
FILE = os.path.join(HERE, "stage4_data", "stage5.npz")
INPLANE, F_SPIN = 0.7, 0.375e-9
E_LIST, PAPER = [0.67, 0.84, 0.93, 1.01], [100, 96, 81, 35]
L, N = s4.L_A, 130                       # 6.5% coverage, as in Fig. 2C
K_SPIN = F_SPIN / (((1.01e6 / q.E_Q_measured) ** 2 - 1) / q.tau ** 2)


def chained(X):
    return 100 * np.mean(it.clusters(X, (L, L), contact=2.5 * q.a) >= 3)


def case(a):
    """(field mT, drive V/um, seed, seconds, time step, seconds with the magnet off after)."""
    B, e, seed, T, dt, T_off = a
    inter = it.Interactions(e * 1e6, 0.3 * q.gamma_t / dt, box=(L, L), inplane=INPLANE, k_spin=K_SPIN)
    rng = np.random.default_rng(seed)
    pos = s4.grid_start(N, L, L, rng)
    psi = rng.choice([0.0, np.pi], N)
    go = lambda p, s, t, b: it.run(p, s, t, dt, e * 1e6, s4.uniform(b * 1e-3), s4.ZERO, inter,
                                   record_every=int(round(2.5 / dt)))
    _, X, P = go(pos, psi, T, B)
    f = [chained(x) for x in X]
    off = chained(go(X[-1], P[-1], T_off, 0.0)[1][-1]) if T_off else np.nan
    return a, np.array(f), off, X[-1], P[-1]


def main():
    cases = [(8.0, e, s, 40.0, s4.DT, 10.0) for e in E_LIST for s in (11, 12, 13)]
    cases += [(19.8, e, s, 20.0, s4.DT, 0) for e in (0.84, 1.01) for s in (11, 12)]
    cases += [(8.0, e, 11, 20.0, s4.DT / 2, 0) for e in (0.93, 1.01)]
    with mp.Pool(min(10, mp.cpu_count())) as pool:
        res = pool.map(case, cases, chunksize=1)
    late = lambda r, n=4: r[1][-n:].mean()          # average over the last 10 s
    out = {}
    print(f"in-plane factor {INPLANE}, spin repulsion {F_SPIN*1e9} nN at contact at 1.01 V/um")
    for e, p in zip(E_LIST, PAPER):
        sel = [r for r in res if r[0][:2] == (8.0, e) and r[0][4] == s4.DT]
        on, off = [late(r) for r in sel], [r[2] for r in sel]
        print(f"8 mT, {e} V/um: chained {np.round(on).astype(int)} %, paper {p} %; "
              f"magnet off 10 s: {np.round(off).astype(int)} %")
        out[f"on_{e}"], out[f"off_{e}"], out[f"X_{e}"] = on, off, sel[0][3]
    for r in res:
        if r[0][0] != 8.0:
            print(f"19.8 mT, {r[0][1]} V/um, start {r[0][2]}: chained {late(r):.0f} %")
        elif r[0][4] != s4.DT:
            ref = [x for x in res if x[0][:3] == r[0][:3] and x[0][4] == s4.DT][0]
            print(f"half time step, {r[0][1]} V/um: {late(r):.0f} % (normal step, same 10-20 s: {ref[1][5:9].mean():.0f} %)")
    np.savez(FILE, **out)
    plot()


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    D = np.load(FILE)
    fig, ax = plt.subplots(1, 5, figsize=(21, 4.3))
    for k, e in enumerate(E_LIST):       # field drawn vertical, like the paper's Fig. 2C
        X = D[f"X_{e}"] * 1e6
        ax[k].add_collection(plt.matplotlib.collections.EllipseCollection(
            [21.6] * N, [21.6] * N, [0] * N, units="x", offsets=X[:, [1, 0]],
            transOffset=ax[k].transData, facecolor="lightgray", edgecolor="k"))
        ax[k].set_xlim(0, L * 1e6); ax[k].set_ylim(0, L * 1e6); ax[k].set_aspect("equal")
        ax[k].set_title(f"model, 8 mT (vertical), {e} V/um"); ax[k].set_xlabel("[um]")
    for key, lab, c in [("on", "model, 8 mT", "tab:blue"), ("off", "model, magnet off 10 s", "tab:gray")]:
        Y = np.array([D[f"{key}_{e}"] for e in E_LIST])
        ax[4].plot(E_LIST, Y.mean(1), "o-", color=c, label=lab)
        ax[4].plot(E_LIST, Y, ".", color=c, alpha=0.5)
    ax[4].plot(E_LIST, PAPER, "k^", ms=9, label="paper Fig. 2C images")
    ax[4].set_ylim(0, 105); ax[4].set_xlabel("drive [V/um]"); ax[4].set_ylabel("% in groups of 3+")
    ax[4].set_title("Stronger drive breaks chains"); ax[4].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "stage5_chain_tuning.png"), dpi=120)


if __name__ == "__main__":
    plot() if sys.argv[1:] == ["plot"] else main()
