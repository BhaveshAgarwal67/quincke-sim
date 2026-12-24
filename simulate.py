"""
simulate.py : a FITTED simulation of the magnetic Quincke rollers paper (sciadv.adh2522).

Stages 1 to 9 ask what follows from the physics. This file asks for something else: one fast
simulation that behaves like the experiment. Each bead has a position, a spin axis and a rolling
direction along it (+1 or -1). What goes in:

  physics    contact between beads, magnetic dipole forces, pull of the magnet, spin axis turning
             to the field, drag
  measured   rolling speed against drive (Fig. 1C), share of twitching beads near 1 V/um (Fig. 1C),
             twitching frequency (ref. 33)
  fitted     repulsion that grows with drive, its bead-to-bead spread, random motion at strong drive
  by hand    crowd rule: a bead with enough neighbours stops twitching and rolls the way they do.
             In the trap it also feels the swirl of the whole crowd; without that, patches turning
             opposite ways can freeze in.
             memory rule: when the drive restarts, most beads start opposite to before. The paper's
             ref. 10 reports such reversals in crowds held by walls. So the reversal is put in, not explained.

Run:  python3 simulate.py                 all checks against the paper, then the figure
      python3 simulate.py plot            redraw the figure from saved data
      python3 simulate.py movie           simulate.mp4
      python3 simulate.py chains 0.9 8    your own drive [V/um] and field [mT]
      python3 simulate.py pile 3B 2.0     your own drive; 3A, 3B or 3C sets the field direction
      python3 simulate.py vortex 1.4      your own drive
"""
import ctypes
import os
import subprocess
import numpy as np
from scipy.spatial import cKDTree
from scipy.interpolate import PchipInterpolator
import quincke_core as q

HERE = os.path.dirname(os.path.abspath(__file__))

FIT = dict(
    F1=0.36e-9, nF=1.576,       # repulsion at contact [N]: F1 * (spin^2 / spin^2 at 1.01 V/um)^nF. Chains, piles
    spread=0.45,               # bead-to-bead spread of that repulsion (log-normal). Chains
    D1=4e-8, nD=2.0,           # random motion: D1 * ((E - 0.93) / 1.37)^nD [m^2/s], zero below 0.93 V/um. Piles
    k_al=20.0, r_al=3.0, n_crowd=6, noise=0.1,   # crowd rule: rate [1/s], range [diameters], neighbours needed
    g_all=2.0,                 # crowd rule in the trap: pull of the whole crowd's swirl, relative to near neighbours
    memory=0.75,               # share of beads that restart opposite to their last direction (0.5 = no memory)
)


class Par(ctypes.Structure):
    _fields_ = [(k, ctypes.c_double) for k in
                "a gam kc dt V D w omega t_sw ms kfk gpsi B0 G ktrap Gr Lx Ly W r_al k_al noise g_all".split()] + \
               [(k, ctypes.c_int) for k in "n kind n_crowd on".split()]


def _library():
    src, lib = os.path.join(HERE, "simulate_kernel.c"), os.path.join(HERE, "__pycache__", "simulate_kernel.so")
    if not os.path.exists(lib) or os.path.getmtime(lib) < os.path.getmtime(src):
        os.makedirs(os.path.dirname(lib), exist_ok=True)
        tmp = f"{lib}.{os.getpid()}"
        subprocess.run(["gcc", "-O3", "-march=native", "-fno-math-errno", "-shared", "-fPIC", src, "-o", tmp, "-lm"], check=True)
        os.replace(tmp, lib)
    return ctypes.CDLL(lib)


LIB = _library()
_d = np.ctypeslib.ndpointer(np.float64, flags="C")
LIB.advance.argtypes = [ctypes.POINTER(Par), ctypes.c_long, _d, _d, _d, np.ctypeslib.ndpointer(np.int32, flags="C"),
                        _d, _d, _d, np.ctypeslib.ndpointer(np.uint64, flags="C")]

_speed = PchipInterpolator(np.r_[0.6, q.E_FIG1C / 1e6, 1.01], np.r_[0.0, q.V_FIG1C, 110e-6])


def speed(e):
    """Rolling speed [m/s] read from Fig. 1C; held at its last value above 1.01 V/um (assumed)."""
    return float(_speed(np.clip(e, 0.6, 1.01)))


KINDS = {"uniform": 0, "trap": 1, "3A": 2, "3B": 3, "3C": 4}


class Sim:
    """kind: "uniform" (B in tesla along x), "trap", or a pile "3A", "3B", "3C". e: drive in V/um."""
    def __init__(self, pos, e, kind="uniform", B=0.0, box=(0, 0), W=0.0, seed=0, dt=1e-4, **fit):
        self.f = dict(FIT, **fit)
        self.pos, self.e, self.rng = np.array(pos[:, :2], float, order="C"), e, np.random.default_rng(seed)
        n = len(pos)
        self.psi = self.rng.uniform(0, 2 * np.pi, n) if kind != "uniform" else self.rng.choice([0.0, np.pi], n)
        self.sg, self.osc = self.rng.choice([-1.0, 1.0], n), np.zeros(n, np.int32)
        self.ph, self.last = self.rng.uniform(0, 2 * np.pi, n), None
        self.z = np.exp(self.f["spread"] * self.rng.standard_normal(n))
        self.vfac = np.clip(1 + 0.1 * self.rng.standard_normal(n), 0.5, 1.5)
        self.state = self.rng.integers(1, 2**63, 2, dtype=np.uint64)
        B0, G = {"3A": (0.190, 25.0), "3B": (0.190, 25.0), "3C": (0.435, 50.0)}.get(kind, (B, 0.0))
        self.p = Par(a=q.a, gam=q.gamma_t, kc=0.15 * q.gamma_t / dt, dt=dt, t_sw=0.5, ms=q.m_s, kfk=q.k_FK,
                     gpsi=q.alpha_aniso / q.zeta_z, B0=B0, G=G, ktrap=1e-9 / 600e-6, Gr=0.020 / 600e-6,
                     Lx=box[0], Ly=box[1], W=W, r_al=self.f["r_al"] * 2 * q.a, k_al=self.f["k_al"],
                     noise=self.f["noise"], g_all=self.f["g_all"], n=n, kind=KINDS[kind], n_crowd=self.f["n_crowd"], on=1)
        self.set_drive(e)
        self.osc[:] = self.rng.random(n) < self.p.w

    def set_drive(self, e):
        f, p, self.e = self.f, self.p, e
        if self.p.on and e <= 0.6 and self.last is None:
            self.last = self.sg.copy()
        if e > 0.6 and self.last is not None:            # restart: the memory rule
            self.sg = np.where(self.rng.random(len(self.sg)) < f["memory"], -self.last, self.last)
            self.last = None
        x = max((e / 0.6) ** 2 - 1, 0.0)
        p.on = int(e > 0.6)
        p.V = speed(e)
        p.w = float(np.clip(0.35 * (e - 0.93) / 0.08, 0, 1))
        p.omega = 0.09 * e * 1e6 / q.E_Q_bulk / q.tau
        p.D = f["D1"] * (max(e - 0.93, 0) / 1.37) ** f["nD"]
        self.frep = f["F1"] * (x / 1.834) ** f["nF"] * self.z

    def run(self, seconds):
        self.pos, self.sg = np.ascontiguousarray(self.pos), np.ascontiguousarray(self.sg)
        if LIB.advance(self.p, int(round(seconds / self.p.dt)), self.pos, self.psi, self.sg, self.osc, self.ph,
                       self.frep, self.vfac, self.state):
            raise FloatingPointError("the run blew up: use a smaller dt")
        return self.pos


def grid(n, Lx, Ly, rng, x0=0.0, y0=0.0):
    nx = int(np.ceil(np.sqrt(n * Lx / Ly))); ny = int(np.ceil(n / nx))
    X, Y = np.meshgrid((np.arange(nx) + 0.5) * Lx / nx, (np.arange(ny) + 0.5) * Ly / ny)
    P = np.stack([X.ravel() + x0, Y.ravel() + y0], 1)
    P = P[rng.permutation(len(P))[:n]]
    return P + rng.uniform(-1e-6, 1e-6, P.shape)


def chained(pos, L, contact=2.5 * q.a):
    """% of beads in groups of 3 or more (neighbours closer than 1.25 diameters, as counted in the paper's images)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    ij = cKDTree(np.mod(pos, L), boxsize=L).query_pairs(contact, output_type="ndarray")
    n = len(pos)
    lab = connected_components(coo_matrix((np.ones(len(ij)), (ij[:, 0], ij[:, 1])), (n, n)), directed=False)[1]
    return 100 * np.mean(np.bincount(lab)[lab] >= 3)


# ---------------------------------------------------------------- the four experiments
L_CHAIN, N_CHAIN = 856e-6, 130


def chains(e, B=8e-3, seed=1, T=40.0, T_off=10.0, dt=1e-4, frames=None, **fit):
    rng = np.random.default_rng(seed)
    s = Sim(grid(N_CHAIN, L_CHAIN, L_CHAIN, rng), e, B=B, box=(L_CHAIN, L_CHAIN), seed=seed, dt=dt, **fit)
    f = []
    for t in np.arange(0, T, 1.0):
        for _ in range(10):
            s.run(0.1)
            if frames is not None: frames.append(s.pos.copy())
        f.append(chained(s.pos, L_CHAIN))
    X = s.pos.copy(); s.p.B0 = 0.0
    off = chained(s.run(T_off), L_CHAIN) if T_off else np.nan
    return dict(on=np.mean(f[-10:]), off=off, X=X, f=f)


WIDTH = 400e-6
N_PILE = {"3A": 519, "3B": 274, "3C": 431}     # set so the depth with the drive off matches the paper


def pile(fig, e, seed=1, T=4.0, dt=1e-5, n=None, frames=None, **fit):
    rng = np.random.default_rng(seed); n = n or N_PILE[fig]
    s = Sim(grid(n, 1150e-6, WIDTH, rng, x0=q.a), e, kind=fig, box=(0, WIDTH), W=1200e-6, seed=seed, dt=dt, **fit)
    d, near = [], []
    for t in np.arange(0, T, 0.1):
        s.run(0.1); d.append(np.percentile(s.pos[:, 0], 90) * 1e6)
        if frames is not None: frames.append(s.pos.copy())
        near.append(np.median(cKDTree(s.pos).query(s.pos, 2)[0][:, 1]))
    k = len(d)
    return dict(d=np.mean(d[-k // 3:]), half=np.mean(d[k // 3:-k // 3]), overlap=100 * (1 - near[-1] / (2 * q.a)), X=s.pos.copy())


def trap(e=1.2, n=600, seed=1, on=5.0, off=5.0, cycles=6, dt=1e-4, frames=None, **fit):
    rng = np.random.default_rng(seed); side = 28e-6 * np.sqrt(n)
    s = Sim(grid(n, side, side, rng, -side / 2, -side / 2), 0.0, kind="trap", seed=seed, dt=dt, **fit)
    s.last = None
    s.run(3.0)
    t, swirl, order, D, now = [], [], [], 0.1, 0.0
    for c in range(cycles):
        for drive, span in ((e, on), (0.0, off)):
            s.set_drive(drive)
            for _ in range(int(round(span / D))):
                old = s.pos.copy(); s.run(D); now += D
                mid, v = (old + s.pos) / 2, (s.pos - old) / D
                w = (mid[:, 0] * v[:, 1] - mid[:, 1] * v[:, 0]) / (np.linalg.norm(mid, axis=1) + 1e-9)
                h = -(mid[:, 0] * np.cos(s.psi) + mid[:, 1] * np.sin(s.psi)) * s.sg
                t.append(now); swirl.append(w.mean() * 1e6); order.append(np.mean(np.sign(h)) if drive else 0.0)
                if frames is not None: frames.append((now, drive, s.pos.copy(), v))
    return dict(t=np.array(t), swirl=np.array(swirl), order=np.array(order), X=s.pos.copy())


# ---------------------------------------------------------------- comparison with the paper
E_CHAIN, PAPER_CHAIN = [0.67, 0.84, 0.93, 1.01], [100, 96, 81, 35]          # counted in Fig. 2C, one image each
E_PILE = [0.0, 1.2, 1.9, 2.3]
PAPER_PILE = {"3A": [464, 524, 611, 712], "3B": [246, 338, 372, 519], "3C": [342, 333, 402, 457]}   # um, one image each
OUT = os.path.join(HERE, "simulate_data.npz")


def _job(c):
    key, name, args, kw = c
    try:
        return key, globals()[name](*args, **kw)
    except FloatingPointError as err:
        return key, str(err)


def spells(r, on=5.0, off=5.0):
    """Mean swirl speed and order in the last 3 s of each spell with the drive on."""
    m = [(r["t"] > c * (on + off) + on - 3) & (r["t"] < c * (on + off) + on + 0.01)
         for c in range(int(round(r["t"][-1] / (on + off))))]
    return np.array([r["swirl"][k].mean() for k in m]), np.array([r["order"][k].mean() for k in m])


def everything():
    import multiprocessing as mp
    seeds = (41, 42, 43)                    # not used while fitting
    J = [(f"pile_{f}_{e}_{s}", "pile", (f, e), dict(seed=s)) for f in PAPER_PILE for e in E_PILE for s in seeds[:2]]
    J += [(f"pile_{f}_2.3_half", "pile", (f, 2.3), dict(seed=41, dt=5e-6, T=2.5)) for f in PAPER_PILE]
    V = {"main": dict(cycles=5), "start 2": {}, "start 3": {}, "start 4": dict(seed=44), "1.6 V/um": dict(e=1.6),
         "half step": dict(dt=5e-5, cycles=2), "no crowd rule": dict(k_al=0.0), "near only": dict(g_all=0.0),
         "no memory": dict(memory=0.5, seed=45), "no memory b": dict(memory=0.5, seed=46)}
    J = [(f"vortex_{k}", "trap", (), dict(dict(cycles=3, seed=41 + i % 3), **v)) for i, (k, v) in enumerate(V.items())] + J
    J += [(f"chain_{e}_{s}", "chains", (e,), dict(seed=s)) for e in E_CHAIN for s in seeds]
    J += [(f"chain_{e}_half", "chains", (e,), dict(seed=41, dt=5e-5)) for e in E_CHAIN]
    J += [(f"chain198_{e}", "chains", (e,), dict(seed=41, B=0.0198, T_off=0)) for e in (0.84, 1.01)]
    with mp.Pool(min(14, mp.cpu_count())) as pool:
        R = dict(pool.imap_unordered(_job, J, chunksize=1))
    bad = {k: v for k, v in R.items() if isinstance(v, str)}
    print("failed runs:", bad or "none")
    out = {f"{k}|{q_}": v for k, r in R.items() if k not in bad for q_, v in r.items()}
    np.savez(OUT, **out)
    report()
    plot()


def report():
    D = np.load(OUT)
    print("CHAINS, 8 mT: % in groups of 3+")
    for e, p in zip(E_CHAIN, PAPER_CHAIN):
        g = lambda k: [round(float(D[f"chain_{e}_{s}|{k}"])) for s in (41, 42, 43)]
        print(f"  {e} V/um: model {g('on')}, paper {p}; magnet off 10 s {g('off')}; half step {float(D[f'chain_{e}_half|on']):.0f}")
    print("  19.8 mT:", {e: round(float(D[f"chain198_{e}|on"])) for e in (0.84, 1.01)}, "(paper 0.84: chains stay)")
    print("PILES: depth holding 90% of the beads [um], and relative to drive off")
    for f, p in PAPER_PILE.items():
        d = np.array([[D[f"pile_{f}_{e}_{s}|d"] for s in (41, 42)] for e in E_PILE])
        h = np.array([[D[f"pile_{f}_{e}_{s}|half"] for s in (41, 42)] for e in E_PILE])
        r = d.mean(1) / d[0].mean()
        print(f"  {f}: model {np.round(d).astype(int).tolist()} paper {p}\n      growth model {np.round(r, 2)} paper {np.round(np.array(p) / p[0], 2)}"
              f"; half step at 2.3: {float(D[f'pile_{f}_2.3_half|d']):.0f}; still changing by {np.abs(d / h - 1).max() * 100:.0f}%"
              f"; overlap {max(float(D[f'pile_{f}_{e}_41|overlap']) for e in E_PILE):.0f}%")
    print("VORTEX: mean swirl speed [um/s] and order (1 = all one way) in each spell")
    for k in sorted({x.split("|")[0] for x in D.files if x.startswith("vortex")}):
        v, o = spells({q_: D[f"{k}|{q_}"] for q_ in ("t", "swirl", "order")})
        print(f"  {k[7:]:14s} swirl {np.round(v).astype(int).tolist()} order {np.round(o, 2).tolist()}")


def _beads(ax, X, box, color="0.75", **kw):
    from matplotlib.collections import EllipseCollection
    X = X * 1e6
    c = EllipseCollection([21.6] * len(X), [21.6] * len(X), [0] * len(X), units="xy", offsets=X, transOffset=ax.transData,
                          facecolor=color, edgecolor="k", lw=0.4)
    ax.add_collection(c)
    ax.set_xlim(box[0], box[1]); ax.set_ylim(box[2], box[3]); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    return c


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    D = np.load(OUT)
    fig = plt.figure(figsize=(15, 13))
    gs = fig.add_gridspec(3, 12)
    L = L_CHAIN * 1e6
    for k, e in enumerate(E_CHAIN):
        ax = fig.add_subplot(gs[0, 2 * k:2 * k + 2])
        _beads(ax, D[f"chain_{e}_41|X"][:, ::-1], (0, L, 0, L)); ax.set_title(f"Chains, {e} V/µm", fontsize=10)
    ax = fig.add_subplot(gs[0, 9:])
    Y = np.array([[D[f"chain_{e}_{s}|on"] for s in (41, 42, 43)] for e in E_CHAIN])
    ax.plot(E_CHAIN, PAPER_CHAIN, "k^--", label="paper"); ax.plot(E_CHAIN, Y.mean(1), "o-", c="tab:blue", label="simulation")
    ax.plot(E_CHAIN, Y, ".", c="tab:blue", alpha=0.5); ax.set_ylim(0, 105); ax.set_xlabel("drive [V/µm]")
    ax.set_ylabel("% in groups of 3+"); ax.set_title("Strong drive breaks chains"); ax.legend()
    for k, e in enumerate(E_PILE):
        ax = fig.add_subplot(gs[1, 2 * k:2 * k + 2])
        _beads(ax, D[f"pile_3B_{e}_41|X"][:, ::-1], (0, WIDTH * 1e6, 0, 800)); ax.set_title(f"Pile (Fig. 3B), {e} V/µm", fontsize=10)
    ax = fig.add_subplot(gs[1, 9:])
    for f, c in zip(PAPER_PILE, ("tab:blue", "tab:orange", "tab:green")):
        d = np.array([[D[f"pile_{f}_{e}_{s}|d"] for s in (41, 42)] for e in E_PILE]).mean(1)
        ax.plot(E_PILE, np.array(PAPER_PILE[f]) / PAPER_PILE[f][0], "^--", c=c, alpha=0.6, label=f"paper {f}")
        ax.plot(E_PILE, d / d[0], "o-", c=c, label=f"simulation {f}")
    ax.set_xlabel("drive [V/µm]"); ax.set_ylabel("depth / depth with drive off"); ax.set_title("Strong drive lifts piles"); ax.legend(fontsize=8)
    ax = fig.add_subplot(gs[2, :3])
    X = D["vortex_main|X"]; _beads(ax, X, (-500, 500, -500, 500)); ax.set_title("Crowd in the trap (during a pause)", fontsize=10)
    ax = fig.add_subplot(gs[2, 4:])
    t = D["vortex_main|t"]
    for c in range(5):
        ax.axvspan(10 * c, 10 * c + 5, color="tab:green", alpha=0.25, label="drive on" if c == 0 else None)
    ax.plot(t, D["vortex_main|swirl"]); ax.axhline(0, c="k", lw=0.5); ax.set_xlabel("time [s]"); ax.set_ylabel("mean swirl speed [µm/s]")
    ax.set_title("The vortex reverses at every restart (reversal rule put in by hand)"); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "simulate.png"), dpi=110)


def _frames(job):
    name, args, kw = job
    fr = []
    globals()[name](*args, frames=fr, **kw)
    return fr


def movie():
    import multiprocessing as mp
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, FFMpegWriter
    jobs = [("chains", (0.76,), dict(seed=41, T=20.0, T_off=0)), ("chains", (1.01,), dict(seed=41, T=20.0, T_off=0)),
            ("pile", ("3B", 0.0), dict(seed=41, T=5.0)), ("pile", ("3B", 2.3), dict(seed=41, T=5.0)), ("trap", (), dict(seed=41, cycles=2))]
    with mp.Pool(5) as pool:
        A, B, P0, P1, V = pool.map(_frames, jobs, chunksize=1)
    fig, ax = plt.subplots(1, 5, figsize=(19, 4.6), gridspec_kw=dict(width_ratios=[1, 1, 0.5, 0.5, 1]))
    L = L_CHAIN * 1e6
    c = [_beads(ax[0], A[0][:, ::-1], (0, L, 0, L)), _beads(ax[1], B[0][:, ::-1], (0, L, 0, L)),
         _beads(ax[2], P0[0][:, ::-1], (0, 400, 0, 800)), _beads(ax[3], P1[0][:, ::-1], (0, 400, 0, 800)),
         _beads(ax[4], V[0][2], (-500, 500, -500, 500))]
    ax[0].set_title("0.76 V/µm, 8 mT: chains"); ax[1].set_title("1.01 V/µm, 8 mT: chains break")
    ax[2].set_title("pile, drive off"); ax[3].set_title("pile, 2.3 V/µm"); title = ax[4].set_title("")

    def draw(k):
        for col, src in zip(c[:2], (A, B)): col.set_offsets(np.mod(src[k], L_CHAIN)[:, ::-1] * 1e6)
        for col, src in zip(c[2:4], (P0, P1)): col.set_offsets(src[min(k // 2, len(src) - 1)][:, ::-1] * 1e6)
        now, on, X, v = V[k]
        spin = np.sign(X[:, 0] * v[:, 1] - X[:, 1] * v[:, 0])
        c[4].set_offsets(X * 1e6); c[4].set_facecolor(np.where(spin[:, None] > 0, [[0.95, 0.6, 0.3]], [[0.4, 0.6, 0.95]]) if on else "0.75")
        title.set_text(f"trap, 1.2 V/µm, drive {'on' if on else 'off'}, {now:4.1f} s")
        return c
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    FuncAnimation(fig, draw, frames=min(len(A), len(V))).save(os.path.join(HERE, "simulate.mp4"), writer=FFMpegWriter(fps=20), dpi=90)


if __name__ == "__main__":
    import sys
    a = sys.argv[1:] or ["all"]
    if a[0] == "all": everything()
    elif a[0] == "plot": report(); plot()
    elif a[0] == "movie": movie()
    elif a[0] == "chains":
        r = chains(float(a[1]), B=float(a[2]) * 1e-3 if len(a) > 2 else 8e-3)
        print(f"{r['on']:.0f}% in groups of 3 or more after 40 s; {r['off']:.0f}% 10 s after the magnet is removed")
    elif a[0] == "pile":
        print(f"90% of the beads lie within {pile(a[1], float(a[2]))['d']:.0f} um of the wall")
    elif a[0] == "vortex":
        v, o = spells(trap(float(a[1]), cycles=3))
        print("swirl speed in each spell [um/s]:", np.round(v), " order:", np.round(o, 2))
