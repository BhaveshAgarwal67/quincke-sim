"""
Stage 6: twitching (back-and-forth oscillation at strong drive).

Adds the Twitch rule from interactions.py to the stage 5 forces, whose two settings are
kept as they were. Nothing here is tuned to chains, piles or the vortex.
  chains : Fig. 2C again at 1.01 V/um, the only Fig. 2C drive inside the twitching range
  piles  : Fig. 3A-C at the paper's drives (0, 1.2, 1.9, 2.3 V/um), with and without twitching
  vortex : the quadratic trap at 1.2 V/um (Fig. 3H), with and without twitching

Run:  python3 stage6_twitching.py [chains|piles|vortex|plot]     (no argument: all)
Times: chains 5 min, piles about 55 min on 12 cores, vortex about 25 min on 4 cores.
"""
import os
import sys
import multiprocessing as mp
import numpy as np
import quincke_core as q
import interactions as it
import stage4_many_rollers as s4
import stage5_chain_tuning as s5

HERE = os.path.dirname(os.path.abspath(__file__))
FILE = lambda name: os.path.join(HERE, "stage4_data", f"stage6_{name}.npz")
WORKERS = min(12, mp.cpu_count())


def forces(E, k, **kw):
    return it.Interactions(E, k, inplane=s5.INPLANE, k_spin=s5.K_SPIN, **kw)


# ------------------------------------------------------------------ chains
def chain_case(a):
    """(label, field mT, oscillating share or None = rule, switch time s, seed, seconds, dt, off s)."""
    label, B, share, t_sw, seed, T, dt, T_off = a
    E, L, N = 1.01e6, s5.L, s5.N
    inter = forces(E, 0.3 * q.gamma_t / dt, box=(L, L))
    rng = np.random.default_rng(seed)
    pos, psi = s4.grid_start(N, L, L, rng), rng.choice([0.0, np.pi], N)
    tw = it.Twitch(N, E, dt, np.random.default_rng(100 + seed), share, t_sw)
    go = lambda p, s, t, b: it.run(p, s, t, dt, E, s4.uniform(b * 1e-3), s4.ZERO, inter,
                                   record_every=int(round(2.5 / dt)), twitch=tw)
    _, X, P = go(pos, psi, T, B)
    f = [s5.chained(x) for x in X]
    off = s5.chained(go(X[-1], P[-1], T_off, 0.0)[1][-1]) if T_off else np.nan
    return label, seed, np.array(f), off, X[-1]


def chains():
    D, seeds = s4.DT, (11, 12, 13)
    kinds = [("no twitching", 8.0, 0.0, 0.5, 40.0, D, 10.0), ("rule, switch 0.5 s", 8.0, None, 0.5, 40.0, D, 10.0),
             ("rule, switch 5 s", 8.0, None, 5.0, 40.0, D, 10.0), ("all oscillate", 8.0, 1.0, 0.5, 40.0, D, 10.0),
             ("rule, 19.8 mT", 19.8, None, 0.5, 40.0, D, 0), ("rule, half step", 8.0, None, 0.5, 40.0, D / 2, 0)]
    cases = [(k[0], *k[1:4], s, *k[4:]) for k in kinds for s in seeds]
    with mp.Pool(WORKERS) as pool:
        res = pool.map(chain_case, sorted(cases, key=lambda c: c[6]), chunksize=1)
    out = {}
    for k in kinds:
        sel = [r for r in res if r[0] == k[0]]
        on, off = [r[2][-4:].mean() for r in sel], [r[3] for r in sel]
        print(f"chains 1.01 V/um, {k[0]:20s}: {np.round(on)} %, magnet off 10 s: {np.round(off)} %", flush=True)
        out["on " + k[0]], out["off " + k[0]], out["X " + k[0]] = on, off, sel[0][4]
    np.savez(FILE("chains"), **out)


# ------------------------------------------------------------------ piles
# 275 rollers per 400 um of wall would pack to about 280 um, the depth seen in Fig. 3B at 0 V.
N_P, LY_P, W_P, T_P = 275, 400e-6, 1200e-6, 6.0
E_P = [0.0, 1.2, 1.9, 2.3]


def pile_case(a):
    name, e, twitching, dt, seed = a
    direction, B0, G = s4.CASES_B[name]
    E = max(e * 1e6, 1.0)        # 1 V/m stands for "off"; the drive is switched off below
    zero = lambda p: 0 * p[:, 0]
    Bmag = lambda p: B0 - G * p[:, 0]
    force = lambda p, t: np.stack([-q.m_of_B(Bmag(p)) * G, zero(p), zero(p)], 1)
    field = {"z": lambda p, t: np.zeros_like(p),
             "across": lambda p, t: np.stack([zero(p), Bmag(p), zero(p)], 1),
             "along": lambda p, t: np.stack([Bmag(p), zero(p), zero(p)], 1)}[direction]
    mom = (lambda p: np.stack([zero(p), zero(p), q.m_of_B(Bmag(p))], 1)) if direction == "z" else None
    inter = forces(E, 0.15 * q.gamma_t / dt, box=(None, LY_P), moment_fn=mom)
    rng = np.random.default_rng(seed)
    pos = s4.grid_start(N_P, W_P - 2 * q.a, LY_P, rng, x0=q.a)
    tw = it.Twitch(N_P, E, dt, np.random.default_rng(100 + seed)) if twitching and e else None
    _, X, _ = it.run(pos, rng.uniform(0, 2 * np.pi, N_P), T_P, dt, E, field, force, inter,
                     record_every=int(round(0.25 / dt)), walls_x=(0, W_P), twitch=tw,
                     on=lambda t: e > 0)
    d90 = np.percentile(X[:, :, 0], 90, axis=1) * 1e6
    near = np.sort(np.linalg.norm(X[-1][:, None, :2] - X[-1][None, :, :2], axis=-1) + 9 * np.eye(N_P), 1)[:, 0]
    return a, d90, 100 * (1 - near.min() / (2 * q.a)), X[-1]


def piles():
    dt = s4.DT_B
    cases = [(n, e, tw, dt, 3) for n in s4.CASES_B for e in E_P for tw in ((True, False) if e else (False,))]
    cases += [("3B x", 2.3, True, dt / 2, 3), ("3B x", 2.3, True, dt, 4), ("3B x", 1.2, True, dt, 4)]
    with mp.Pool(WORKERS) as pool:
        res = pool.map(pile_case, sorted(cases, key=lambda c: c[3]), chunksize=1)
    out = {}
    for a, d90, overlap, X in sorted(res, key=lambda r: str(r[0])):
        print(f"pile {a[0]}, {a[1]} V/um, twitching {a[2]!s:5}, step {a[3]:.0e}, start {a[4]}: 90% within "
              f"{d90[-4:].mean():.0f} um (at half time {d90[len(d90)//2]:.0f}), worst overlap {overlap:.0f}%", flush=True)
        if a[3:] == (dt, 3):
            out[f"d_{a[0]}_{a[1]}_{a[2]}"], out[f"X_{a[0]}_{a[1]}_{a[2]}"] = d90[-4:].mean(), X
    np.savez(FILE("piles"), **out)


# ------------------------------------------------------------------ vortex
def vortex_case(a):
    twitching, A = a
    N, E = 300, 1.2e6
    inter = forces(E, s4.K_C, align=A)
    rng = np.random.default_rng(5)
    pos = s4.grid_start(N, 500e-6, 500e-6, rng, x0=-250e-6, y0=-250e-6)
    tw = it.Twitch(N, E, s4.DT, np.random.default_rng(105)) if twitching else None
    ts, X, _ = it.run(pos, rng.uniform(0, 2 * np.pi, N), s4.T_END, s4.DT, E, s4.trap_field, s4.trap_force,
                      inter, record_every=400, on=lambda t: not (s4.T_ON <= t < s4.T_OFF), twitch=tw)
    # net swirl speed from displacements over 0.5 s, as an experiment would measure it
    m = 5
    mid, d = 0.5 * (X[m:] + X[:-m]), (X[m:] - X[:-m]) / (ts[m:] - ts[:-m])[:, None, None]
    r = np.linalg.norm(mid[..., :2], axis=-1) + 1e-9
    swirl = np.mean((mid[..., 0] * d[..., 1] - mid[..., 1] * d[..., 0]) / r, axis=1) * 1e6
    return a, 0.5 * (ts[m:] + ts[:-m]), swirl, X[-1]


def vortex():
    cases = [(tw, A) for tw in (False, True) for A in (0.0, 30.0)]
    with mp.Pool(4) as pool:
        res = pool.map(vortex_case, cases, chunksize=1)
    out = {}
    for (tw, A), t, v, X in res:
        a, b = v[(t > 15) & (t < 19.5)].mean(), v[t > 27].mean()
        print(f"trap 1.2 V/um, twitching {tw!s:5}, alignment {A:.0f}/s: mean swirl {a:+.1f} um/s before the pause, "
              f"{b:+.1f} after (roller speed {q.steady_speed(1.2e6)*1e6:.0f} um/s)", flush=True)
        out[f"t_{tw}_{A:.0f}"], out[f"v_{tw}_{A:.0f}"] = t, v
    np.savez(FILE("vortex"), **out)


# ------------------------------------------------------------------ figure
# Depth holding 90% of the rollers in Fig. 3A-C [um] at the drives E_P, measured from the
# darkness of the images (one image each, dense layers partly saturated: rough).
PAPER_PILE = {"3A z": [464, 524, 611, 712], "3B x": [246, 338, 372, 519], "3C y": [342, 333, 402, 457]}


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C, Pi, V = (np.load(FILE(n)) for n in ("chains", "piles", "vortex"))
    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    kinds = ["no twitching", "rule, switch 0.5 s", "rule, switch 5 s", "all oscillate"]
    for key, c, dx in (("on ", "tab:blue", -0.18), ("off ", "tab:gray", 0.18)):
        Y = [C[key + k] for k in kinds]
        ax[0, 0].bar(np.arange(4) + dx, [y.mean() for y in Y], 0.34, color=c, alpha=0.6,
                     label="8 mT" if key == "on " else "magnet off 10 s")
        for i, y in enumerate(Y):
            ax[0, 0].plot([i + dx] * len(y), y, "k.", ms=5)
    ax[0, 0].axhline(s5.PAPER[-1], color="k", ls="--", label="paper, 8 mT (one image)")
    ax[0, 0].set_xticks(range(4), ["none", "switch 0.5 s", "switch 5 s", "all beads"])
    ax[0, 0].set_xlabel("twitching"); ax[0, 0].set_ylabel("% in groups of 3+")
    ax[0, 0].set_title("Chains at 1.01 V/um"); ax[0, 0].legend(fontsize=8)
    for a, name in zip((ax[0, 1], ax[0, 2], ax[1, 0]), PAPER_PILE):
        p = np.array(PAPER_PILE[name])
        d = lambda tw: np.array([Pi[f"d_{name}_{e}_{tw and e > 0}"] for e in E_P])
        a.plot(E_P, p / p[0], "k^--", label="paper image")
        a.plot(E_P, d(False) / d(False)[0], "s-", color="tab:orange", label="model, no twitching")
        a.plot(E_P, d(True) / d(True)[0], "o-", color="tab:blue", label="model, twitching")
        a.set_ylim(0.8, 2.2); a.set_xlabel("drive [V/um]"); a.set_ylabel("pile depth / depth at zero drive")
        a.set_title(f"Pile, Fig. {name[:2]} (field along {name[3]})"
                    + (", overlaps too large" if name[:2] == "3C" else "")); a.legend(fontsize=8)
    for tw, c in ((False, "tab:orange"), (True, "tab:blue")):
        for A, ls in ((0, ":"), (30, "-")):
            ax[1, 1].plot(V[f"t_{tw}_{A}"], V[f"v_{tw}_{A}"], ls, color=c,
                          label=("twitching" if tw else "no twitching") + (", aligned" if A else ""))
    ax[1, 1].axvspan(s4.T_ON, s4.T_OFF, color="k", alpha=0.1)
    ax[1, 1].set_xlabel("time [s]"); ax[1, 1].set_ylabel("mean swirl speed [um/s]")
    ax[1, 1].set_title("Trap at 1.2 V/um (grey: drive off)"); ax[1, 1].legend(fontsize=8)
    for e, dx in ((0.0, 0), (2.3, 480)):
        X = Pi[f"X_3B x_{e}_{e > 0}"] * 1e6
        ax[1, 2].add_collection(matplotlib.collections.EllipseCollection(
            [21.6] * N_P, [21.6] * N_P, [0] * N_P, units="x", offsets=np.c_[X[:, 1] + dx, X[:, 0]],
            transOffset=ax[1, 2].transData, facecolor="lightgray", edgecolor="k", lw=0.5))
        ax[1, 2].text(dx + 200, 560, f"{e} V/um", ha="center")
    ax[1, 2].set_xlim(-20, 900); ax[1, 2].set_ylim(0, 600); ax[1, 2].set_aspect("equal")
    ax[1, 2].set_title("Model pile, field across (as Fig. 3B), twitching"); ax[1, 2].set_xlabel("[um]")
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "stage6_twitching.png"), dpi=120)


if __name__ == "__main__":
    todo = sys.argv[1:] or ["chains", "piles", "vortex", "plot"]
    for name in todo:
        {"chains": chains, "piles": piles, "vortex": vortex, "plot": plot}[name]()
