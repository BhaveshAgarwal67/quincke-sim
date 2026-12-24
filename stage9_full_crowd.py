"""
Stage 9: crowds with the neighbours' electric field, both electrodes and nothing fitted between beads.
See crowd2.py for the ingredients.

Run:  python3 stage9_full_crowd.py [vortex|restart|chains|piles|plot]     (no argument: all)
Times, all four at once on 15 processes: 7 to 8 min each, piles 18 min.
"""
import os
import sys
import time
import multiprocessing as mp
import numpy as np
import quincke_core as q
import stage4_many_rollers as s4
from crowd2 import Crowd2

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = lambda name: os.path.join(HERE, "stage4_data", f"stage9_{name}.npz")
WORKERS = int(os.environ.get("STAGE9_WORKERS", min(12, mp.cpu_count())))
CHUNK = 0.1


def trap(a):
    """a: seed, spells = [(drive on?, seconds), ...], e, n, dt, and options kw for Crowd2."""
    t0 = time.time()
    e, n, dt = a.get("e", 1.2) * 1e6, a.get("n", 300), a.get("dt", s4.DT)
    rng = np.random.default_rng(a["seed"])
    side = 500e-6 * np.sqrt(n / 300)
    c = Crowd2(s4.grid_start(n, side, side, rng, -side / 2, -side / 2), rng.uniform(0, 2 * np.pi, n), e, dt, rng,
               kind=1, ktrap=s4.K_TRAP, Gr=s4.G_R, **a.get("kw", {}))
    if a.get("start") == "rolling":
        c.Q[:] = c.roll_state
    out = {k: [] for k in ("on", "order", "rolling", "swirl", "radius")}
    snaps = []
    for on, span in a["spells"]:
        for _ in range(int(round(span / CHUNK))):
            old = c.pos.copy()
            m, s = c.advance(int(round(CHUNK / dt)), on)
            mid, d = 0.5 * (c.pos + old), (c.pos - old) / CHUNK
            r = np.linalg.norm(mid, axis=1) + 1e-9
            tang = (-mid[:, 0] * np.cos(c.psi) - mid[:, 1] * np.sin(c.psi)) / r
            out["on"].append(on); out["order"].append(np.mean(np.sign(m * tang) * (np.abs(m) > 0.5 * s)) if on else 0.0)
            out["rolling"].append(np.mean(np.abs(m) > 0.5 * s) if on else 0.0)
            out["swirl"].append(np.mean((mid[:, 0] * d[:, 1] - mid[:, 1] * d[:, 0]) / r) * 1e6)
            out["radius"].append(np.median(r) * 1e6)
        snaps.append(np.c_[c.pos, m * tang])
    return dict({k: np.array(v) for k, v in out.items()}, snaps=np.array(snaps), wall=time.time() - t0)


def _job(ka):
    try:
        return ka[0], trap(ka[1])
    except FloatingPointError as err:
        return ka[0], str(err)


def run_all(name, cases, func=_job):
    t0 = time.time()
    with mp.Pool(WORKERS) as pool:
        res = dict(pool.imap_unordered(func, list(enumerate(cases)), chunksize=1))
    res = [res[k] for k in range(len(cases))]
    out = {"n": len(cases)}
    for k, (a, r) in enumerate(zip(cases, res)):
        out[f"case{k}"] = repr(a)
        out.update({f"{key}{k}": v for key, v in r.items()} if isinstance(r, dict) else {})
    np.savez(DATA(name), **out)
    print(f"[{name}: {time.time()-t0:.0f} s]", flush=True)
    return res


def table(rows, res):
    per = len(res) // len(rows)
    for k, label in enumerate(rows):
        R = [r for r in res[k * per:(k + 1) * per] if isinstance(r, dict)]
        f = lambda key: np.array([r[key][-5:].mean() for r in R])
        print(f"{label:46s} roll {100*f('rolling').mean() if R else np.nan:3.0f}%  order {np.round(f('order'), 2)} "
              f"swirl {np.round(f('swirl'))} r {f('radius').mean() if R else np.nan:.0f}" + ("" if len(R) == per else f"  BLEW UP {per-len(R)}"), flush=True)


# ------------------------------------------------------------------ chains (Fig. 2C)
def chain_job(ka):
    """Chains at 8 mT with the magnet on, then off. a: e, seed, on, off (seconds), kw."""
    import stage5_chain_tuning as s5
    k, a = ka
    dt, L, N, e = a.get("dt", s4.DT), s5.L, s5.N, a["e"] * 1e6
    rng = np.random.default_rng(a["seed"])
    c = Crowd2(s4.grid_start(N, L, L, rng), rng.choice([0.0, np.pi], N), e, dt, rng, kind=0, Bx=a.get("B", 8.0) * 1e-3,
               box=(L, L), **a.get("kw", {}))
    f, roll, near = [], [], []
    try:
        for part, span in (("on", a["on"]), ("off", a["off"])):
            if part == "off":
                c.p.Bx = 0.0; X = c.pos.copy()
            for _ in range(int(round(span / 0.5))):
                m, s = c.advance(int(round(0.5 / dt)))
                f.append(s5.chained(np.c_[c.pos, 0 * c.pos[:, 0]])); roll.append(np.mean(np.abs(m) > 0.5 * s))
    except FloatingPointError as err:
        return k, str(err)
    n = int(round(a["on"] / 0.5))
    return k, dict(chained=np.array(f), rolling=np.array(roll), n_on=n, X=X, Xoff=c.pos.copy(), psi=c.psi.copy())


# ------------------------------------------------------------------ piles (Fig. 3A-C)
def pile_job(ka):
    """275 beads on 400 um of wall, as stage 6. The contact is 4 times stiffer than there."""
    k, a = ka
    kind, B0, G = {"3A": (2, 0.190, 25.0), "3B": (3, 0.190, 25.0), "3C": (4, 0.435, 50.0)}[a["fig"]]
    dt, n, Ly, W, e = a.get("dt", 2e-5), 275, 400e-6, 1200e-6, a["e"]
    rng = np.random.default_rng(3)
    c = Crowd2(s4.grid_start(n, W - 2 * q.a, Ly, rng, x0=q.a), rng.uniform(0, 2 * np.pi, n), max(e, 1e-3) * 1e6, dt, rng,
               kind=kind, B0=B0, G=G, box=(0, Ly), wall=W, kc=a.get("kc", 0.3), sub=1, **a.get("kw", {}))
    d90, roll = [], []
    try:
        for _ in range(int(round(a["T"] / 0.25))):
            m, s = c.advance(int(round(0.25 / dt)), e > 0)
            d90.append(np.percentile(c.pos[:, 0], 90) * 1e6); roll.append(np.mean(np.abs(m) > 0.5 * s) if e else 0)
    except FloatingPointError as err:
        return k, str(err)
    d = c.pos[:, None] - c.pos[None]; d[..., 1] -= Ly * np.round(d[..., 1] / Ly)
    near = np.linalg.norm(d, axis=-1) + 9 * np.eye(n)
    return k, dict(d90=np.array(d90), rolling=np.array(roll), X=c.pos.copy(), overlap=100 * (1 - near.min() / (2 * q.a)))


# ------------------------------------------------------------------ the runs reported in NOTES.md
ALL = dict(flow=1, adv=1, field=1, fel=1)                      # everything derived, nothing fitted
CELL35, CELL31, ONE = 35e-6 / q.a, 30.9e-6 / q.a, 30.0         # cell heights in radii; ONE = top plate far away
E_C, PAPER_C, E_P = [0.67, 0.84, 0.93, 1.01], [100, 96, 81, 35], [0.0, 1.2, 1.9, 2.3]
PAPER_P = {"3A": [464, 524, 611, 712], "3B": [246, 338, 372, 519], "3C": [342, 333, 402, 457]}
VORTEX = [("35 um cell, 0.95 V/um", 0.95, dict(ALL, cell=CELL35)), ("35 um cell, 1.0 V/um", 1.0, dict(ALL, cell=CELL35)),
          ("35 um cell, 1.1 V/um", 1.1, dict(ALL, cell=CELL35)), ("35 um cell, 1.2 V/um", 1.2, dict(ALL, cell=CELL35)),
          ("no top plate, 0.95 V/um", 0.95, dict(ALL, cell=ONE)), ("no top plate, 1.05 V/um", 1.05, dict(ALL, cell=ONE)),
          ("no top plate, 1.2 V/um", 1.2, dict(ALL, cell=ONE)),
          ("no top plate, not carried, 0.95 V/um", 0.95, dict(ALL, cell=ONE, adv=0)),
          ("no top plate, turning only, 0.95 V/um", 0.95, dict(ALL, cell=ONE, adv=0, field=0))]


def vortex():
    table([v[0] for v in VORTEX], run_all("vortex", [dict(e=e, seed=s, spells=[(True, 2.5)], kw=k)
                                                     for _, e, k in VORTEX for s in range(4)]))


def restart():
    kw = dict(ALL, cell=ONE)
    cases = [dict(e=0.95, seed=s, spells=[(True, 1.5), (False, 1.0)] * 5, kw=kw) for s in range(20, 25)]
    cases += [dict(e=0.95, seed=s, spells=[(True, 1.5)], dt=s4.DT / 2, kw=kw) for s in range(2)]
    for a, r in zip(cases, run_all("restart", cases)):
        print("no top plate, 0.95 V/um" + (", half step" if "dt" in a else "") + ": order at the end of each spell",
              r if isinstance(r, str) else [round(r["order"][25 * c + 12:25 * c + 15].mean(), 2) for c in range(len(a["spells"]) // 2 or 1)], flush=True)


def chains():
    kw = dict(ALL, cell=CELL31)
    cases = [dict(e=e, seed=s, on=20, off=10, kw=kw) for e in E_C + [0.88] for s in (11, 12, 13)]
    cases += [dict(e=e, seed=s, on=10, off=0.5, dt=s4.DT / 2, kw=kw) for e in (0.84, 0.88) for s in (11, 12)]
    for a, r in zip(cases, run_all("chains", cases, chain_job)):
        n = r["n_on"]
        print(f"chains {a['e']} V/um start {a['seed']}{' half step' if 'dt' in a else ''}: 8 mT {r['chained'][n-10:n].mean():.0f}%, "
              f"at 10 s {r['chained'][15:20].mean():.0f}%, magnet off {r['chained'][-1]:.0f}%, rolling {100*r['rolling'][n-1]:.0f}%", flush=True)


def piles():
    cases = [dict(fig=f, e=e, T=4.0, kw=dict(ALL, cell=CELL35)) for f in PAPER_P for e in E_P]
    for a, r in zip(cases, run_all("piles", cases, pile_job)):
        print(f"pile {a['fig']} {a['e']} V/um: " + (r if isinstance(r, str) else f"90% within {r['d90'][-4:].mean():.0f} um "
              f"(at half time {r['d90'][len(r['d90'])//2]:.0f}), rolling {100*r['rolling'][-1]:.0f}%, worst overlap {r['overlap']:.0f}%")
              + f"   paper {PAPER_P[a['fig']][E_P.index(a['e'])]}", flush=True)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    V, C, P = (np.load(DATA(n)) for n in ("vortex", "chains", "piles"))
    fig, ax = plt.subplots(2, 3, figsize=(16, 10))
    for col, (row, title) in enumerate(((0, "35 um cell"), (4, "No top plate"))):
        k = 4 * row + 0
        X = V[f"snaps{k}"][-1]; s = np.sign(X[:, 2])
        r = np.linalg.norm(X[:, :2], axis=1)[:, None] + 1e-12
        v = s[:, None] * np.c_[-X[:, 1], X[:, 0]] / r
        ax[0, col].quiver(X[:, 0] * 1e6, X[:, 1] * 1e6, v[:, 0], v[:, 1], scale=32, width=0.004,
                          color=np.where(s > 0, "tab:red", "tab:blue"))
        ax[0, col].set_aspect("equal"); ax[0, col].set_xlabel("[um]")
        ax[0, col].set_title(f"{title}, 0.95 V/um: spin direction of each bead")
    rows = list(range(len(VORTEX)))
    for i in rows:
        y = [abs(V[f"order{4*i+j}"][-5:].mean()) for j in range(4)]
        ax[0, 2].plot(y, [i] * 4, "o", color="tab:blue" if VORTEX[i][2]["cell"] == ONE else "tab:orange", alpha=0.7)
    ax[0, 2].set_yticks(rows, [v[0] for v in VORTEX]); ax[0, 2].invert_yaxis()
    ax[0, 2].set_xlabel("net spin direction (1 = all one way)"); ax[0, 2].set_title("Who makes a vortex?")
    for key, c, mk in (("on", "tab:blue", "o"), ("off", "tab:gray", "s")):
        E = sorted(E_C + [0.88]); Y = []
        for e in E:
            sel = [k for k in range(int(C["n"])) if eval(str(C[f"case{k}"]))["e"] == e and "dt" not in eval(str(C[f"case{k}"]))]
            Y.append([C[f"chained{k}"][int(C[f"n_on{k}"])-10:int(C[f"n_on{k}"])].mean() if key == "on" else C[f"chained{k}"][-1] for k in sel])
        Y = np.array(Y)
        ax[1, 0].plot(E, Y.mean(1), "-", color=c, label="model, 8 mT" if key == "on" else "model, magnet off 10 s")
        ax[1, 0].plot(np.repeat(E, 3), Y.ravel(), mk, color=c, ms=4, alpha=0.6)
    ax[1, 0].plot(E_C, PAPER_C, "k^--", label="paper, 8 mT (one image each)")
    ax[1, 0].set_xlabel("drive [V/um]"); ax[1, 0].set_ylabel("% in groups of 3+"); ax[1, 0].legend(fontsize=9)
    ax[1, 0].set_title("Chains, nothing fitted between beads")
    for f, c in zip(PAPER_P, ("tab:blue", "tab:orange", "tab:green")):
        d = np.array([P[f"d90{k}"][-4:].mean() for k in range(12) if eval(str(P[f"case{k}"]))["fig"] == f])
        ax[1, 1].plot(E_P, d / d[0], "o-", color=c, label=f"model, Fig. {f}")
        ax[1, 1].plot(E_P, np.array(PAPER_P[f]) / PAPER_P[f][0], "^--", color=c, alpha=0.6, label=f"paper, Fig. {f}")
    ax[1, 1].set_xlabel("drive [V/um]"); ax[1, 1].set_ylabel("pile depth / depth at zero drive"); ax[1, 1].legend(fontsize=8)
    ax[1, 1].set_title("Piles, nothing fitted between beads")
    for j in range(4):
        ax[1, 2].plot(V[f"t{j}"] if f"t{j}" in V else (np.arange(25) + .5) * CHUNK, V[f"swirl{j}"], color="tab:orange", label="35 um cell" if j == 0 else None)
        ax[1, 2].plot((np.arange(25) + .5) * CHUNK, V[f"swirl{16+j}"] / 30, color="tab:blue", label="no top plate, divided by 30" if j == 0 else None)
    ax[1, 2].axhline(0, color="k", lw=0.5); ax[1, 2].legend(fontsize=9)
    ax[1, 2].set_xlabel("time after switch-on [s]"); ax[1, 2].set_ylabel("mean swirl speed [um/s]"); ax[1, 2].set_title("Motion at 0.95 V/um")
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "stage9_full_crowd.png"), dpi=110)


if __name__ == "__main__":
    for name in sys.argv[1:] or ["vortex", "restart", "chains", "piles", "plot"]:
        globals()[name]()
