"""
Stage 4: many interacting rollers (chains, crowding in a gradient, the trap vortex).

Uses the reduced roller model from stage 3 plus the pair forces in interactions.py.
What we compare with the paper (Reyes Garza et al., Sci. Adv. 2023):
  A. In a uniform field, rollers form chains along the field that break up when
     the field is removed; stronger electric drive favours free rollers.
  B. In the 25 T/m gradient, rollers build a steady density profile like
     sedimentation.
  C. In a quadratic trap, a dense crowd forms a vortex turning one way, and the
     direction reverses when the drive is switched off and on.

The parts run separately (each spreads its cases over CPU cores) and save their
results; "plot" then draws the figure:
    python3 stage4_many_rollers.py A      (minutes)
    python3 stage4_many_rollers.py B
    python3 stage4_many_rollers.py C
    python3 stage4_many_rollers.py plot
"""
import os
import sys
import multiprocessing as mp
import numpy as np
import quincke_core as q
import interactions as it

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "stage4_data")
os.makedirs(DATA, exist_ok=True)
DT = 2.5e-4                          # time step [s]
K_C = 0.3 * q.gamma_t / DT           # contact spring: removes 30% of an overlap per step
ZERO = lambda p, t: np.zeros_like(p)


def grid_start(N, Lx, Ly, rng, x0=0.0, y0=0.0):
    """Non-overlapping start: a jittered grid filling an Lx by Ly box."""
    nx = int(np.ceil(np.sqrt(N * Lx / Ly))); ny = int(np.ceil(N / nx))
    X, Y = np.meshgrid((np.arange(nx) + 0.5) * Lx / nx, (np.arange(ny) + 0.5) * Ly / ny)
    pos = np.stack([X.ravel() + x0, Y.ravel() + y0, 0 * X.ravel()], 1)[:N]
    pos[:, :2] += rng.uniform(-3e-6, 3e-6, (N, 2))
    return pos


def uniform(Bx):
    return lambda p, t: np.tile([Bx, 0.0, 0.0], (len(p), 1))


# ------------------------------------------------------------------ Part A
L_A, N_A, T_A = 856e-6, 200, 20.0        # periodic box, area fraction about 10%
E_PAPER = [0.67, 0.84, 0.93, 1.01]       # drive fields of the paper's Fig. 2C [V/um]
B_LIST = [3, 8, 11]                      # [mT]; the paper's Fig. 2C uses 8 mT
SEEDS = [1, 2]


def chain_case(args):
    """One box: chain it for T_A seconds, then (one case only) switch the field off."""
    B_mT, E_um, seed = args
    E, L = E_um * 1e6, L_A
    inter = it.Interactions(E, K_C, box=(L, L))
    rng = np.random.default_rng(seed)
    pos = grid_start(N_A, L, L, rng)
    psi = rng.choice([0.0, np.pi], N_A)
    ts, X, P = it.run(pos, psi, T_A, DT, E, uniform(B_mT * 1e-3), ZERO, inter, record_every=4000)
    frac = [np.mean(it.clusters(x, (L, L)) >= 3) for x in X]
    off = None
    if B_mT == 8 and seed == SEEDS[0]:
        _, X2, _ = it.run(X[-1], P[-1], 5.0, DT, E, uniform(0.0), ZERO, inter, record_every=4000)
        off = np.mean(it.clusters(X2[-1], (L, L)) >= 3)
    return B_mT, E_um, seed, np.array(frac), X[-1], P[-1], off


def part_A():
    """Chains in a uniform field, at the paper's own fields and drives."""
    cases = [(b, e, s) for b in B_LIST for e in E_PAPER for s in SEEDS]
    with mp.Pool(min(9, mp.cpu_count())) as pool:
        res = pool.map(chain_case, cases, chunksize=1)
    out = {}
    for b in B_LIST:
        for e in E_PAPER:
            sel = [r for r in res if r[0] == b and r[1] == e]
            end = [r[3][-1] for r in sel]
            print(f"B={b} mT, E={e} V/um: chained (3+) at {T_A:.0f} s = "
                  + ", ".join(f"{x*100:.0f}%" for x in end)
                  + f"   (at {T_A/2:.0f} s: " + ", ".join(f"{r[3][len(r[3])//2]*100:.0f}%" for r in sel) + ")"
                  + "".join(f"   field off 5 s: {r[6]*100:.0f}%" for r in sel if r[6] is not None), flush=True)
            out[f"end_{b}_{e}"] = np.array(end)
            out[f"X_{b}_{e}"], out[f"P_{b}_{e}"] = sel[0][4], sel[0][5]
    np.savez(os.path.join(DATA, "A.npz"), **out)


# ------------------------------------------------------------------ Part B
CASES_B = {   # paper panel: (field direction, field at strong end [T], gradient [T/m])
    "3A z": ("z", 0.190, 25.0),          # vertical field
    "3B x": ("across", 0.190, 25.0),     # in the plane, at right angles to the pull
    "3C y": ("along", 0.435, 50.0),      # in the plane, along the pull, stronger magnet
}
W_B, LY_B, N_B = 1200e-6, 800e-6, 300
# The pull stacks up through a deep pile, so it needs a stiffer contact and a smaller
# step than the other parts (at DT the pile overlaps and the run blows up).
DT_B = 4e-5
K_B = 0.15 * q.gamma_t / DT_B


def gradient_case(name):
    direction, B0, G = CASES_B[name]
    E = 1.4 * q.E_Q_measured
    Bmag = lambda p: B0 - G * p[:, 0]
    force = lambda p, t: np.stack([-q.m_of_B(Bmag(p)) * G, 0 * p[:, 0], 0 * p[:, 0]], 1)
    zero = lambda p: 0 * p[:, 0]
    field = {"z": lambda p, t: np.zeros_like(p),             # no in-plane steering
             "across": lambda p, t: np.stack([zero(p), Bmag(p), zero(p)], 1),
             "along": lambda p, t: np.stack([Bmag(p), zero(p), zero(p)], 1)}[direction]
    mom = (lambda p: np.stack([zero(p), zero(p), q.m_of_B(Bmag(p))], 1)) if direction == "z" else None
    inter = it.Interactions(E, K_B, box=(None, LY_B), moment_fn=mom)
    rng = np.random.default_rng(3)
    pos = grid_start(N_B, W_B - 2 * q.a, LY_B, rng, x0=q.a)
    psi = rng.uniform(0, 2 * np.pi, N_B)
    ts, X, P = it.run(pos, psi, 2.5, DT_B, E, field, force, inter, record_every=2500, walls_x=(0, W_B))
    return ts, X


def part_B():
    """Crowding in the paper's gradients, with the field directions given in Fig. 3A-C.

    (The paper used 1.2 to 2.3 V/um here, which is in the twitching range. The model
    has no twitching, so this runs at 1.4 E_Q = 0.84 V/um instead.)
    """
    with mp.Pool(3) as pool:
        res = dict(zip(CASES_B, pool.map(gradient_case, CASES_B)))
    out = {}
    for name, (ts, X) in res.items():
        half, end = X[len(X) // 2, :, 0], X[-1, :, 0]
        print(f"gradient, Fig. {name}: half within {np.median(end)*1e6:.0f} um, 90% within"
              f" {np.percentile(end, 90)*1e6:.0f} um of the wall (at half time {np.percentile(half, 90)*1e6:.0f};"
              f" packed layer about {N_B*np.pi*q.a**2/0.9/LY_B*1e6:.0f} um)", flush=True)
        out["X_" + name[:2]] = X
    np.savez(os.path.join(DATA, "B.npz"), W=W_B, Ly=LY_B, **out)


# ------------------------------------------------------------------ Part C
K_TRAP = 1.0e-9 / 600e-6
G_R = 0.020 / 600e-6


def trap_field(p, t):
    B = G_R * p.copy(); B[:, 2] = 0.0; return B


def trap_force(p, t):
    F = -K_TRAP * p.copy(); F[:, 2] = 0.0; return F


def polarization(X, P):
    """+1 if every roller circles counter-clockwise, -1 if all clockwise."""
    vx, vy = np.sin(P), -np.cos(P)
    r = np.linalg.norm(X[..., :2], axis=-1) + 1e-12
    return np.mean((X[..., 0] * vy - X[..., 1] * vx) / r, axis=-1)


T_ON, T_OFF, T_END = 20.0, 22.0, 32.0    # drive on until T_ON, off until T_OFF, on again


def vortex_case(A):
    N, E = 300, 1.4 * q.E_Q_measured
    inter = it.Interactions(E, K_C, align=A)
    rng = np.random.default_rng(5)
    pos = grid_start(N, 500e-6, 500e-6, rng, x0=-250e-6, y0=-250e-6)
    psi = rng.uniform(0, 2 * np.pi, N)
    return it.run(pos, psi, T_END, DT, E, trap_field, trap_force, inter, record_every=400,
                  on=lambda t: not (T_ON <= t < T_OFF))


def part_C():
    """Dense crowd in the quadratic trap, without and with the alignment rule."""
    align = [0.0, 30.0]
    with mp.Pool(2) as pool:
        res = pool.map(vortex_case, align)
    out = {}
    for A, (ts, X, P) in zip(align, res):
        pol = polarization(X, P)
        i = np.searchsorted(ts, T_ON - 0.1)
        print(f"trap, alignment A={A:.0f}/s: order {pol[i]:+.2f} before the pause, {pol[-1]:+.2f} at the end;"
              f" median radius {np.median(np.linalg.norm(X[i,:,:2],axis=1))*1e6:.0f} um,"
              f" crowd centre {np.linalg.norm(X[i,:,:2].mean(0))*1e6:.0f} um off axis", flush=True)
        out[f"ts_{int(A)}"], out[f"pol_{int(A)}"] = ts, pol
        out[f"X_{int(A)}"], out[f"P_{int(A)}"] = X[i], P[i]
    np.savez(os.path.join(DATA, "C.npz"), **out)


# ------------------------------------------------------------------ figure
def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    A = np.load(os.path.join(DATA, "A.npz")); B = np.load(os.path.join(DATA, "B.npz"))
    C = np.load(os.path.join(DATA, "C.npz"))
    fig, ax = plt.subplots(2, 3, figsize=(15, 9))

    for k, e in enumerate([0.67, 1.01]):
        X, P = A[f"X_8_{e}"], A[f"P_8_{e}"]
        ax[0, k].scatter(X[:, 0] * 1e6, X[:, 1] * 1e6, s=6, c=np.where(np.cos(P) > 0, "tab:red", "tab:blue"))
        ax[0, k].set_title(f"A. 8 mT along x, {e} V/um, {T_A:.0f} s"); ax[0, k].set_aspect("equal")
        ax[0, k].set_xlim(0, L_A * 1e6); ax[0, k].set_ylim(0, L_A * 1e6); ax[0, k].set_xlabel("x [um]")
    for b, mk in zip(B_LIST, ["o-", "s-", "^-"]):
        Y = np.array([A[f"end_{b}_{e}"] for e in E_PAPER]) * 100
        line, = ax[0, 2].plot(E_PAPER, Y.mean(1), mk, label=f"{b} mT")
        ax[0, 2].plot(E_PAPER, Y, ".", color=line.get_color(), alpha=0.5)
    ax[0, 2].set_xlabel("drive field [V/um]"); ax[0, 2].set_ylabel("% of rollers in chains of 3+")
    ax[0, 2].set_ylim(0, 100)
    ax[0, 2].set_title("A. Does stronger drive break chains? (paper: yes)"); ax[0, 2].legend(fontsize=8)

    for name in CASES_B:
        ax[1, 0].hist(B["X_" + name[:2]][-1, :, 0] * 1e6, bins=40, range=(0, W_B * 1e6), histtype="step",
                      lw=1.8, label=f"as Fig. {name}")
    ax[1, 0].set_xlabel("distance from strong-field wall [um]"); ax[1, 0].set_ylabel("rollers")
    ax[1, 0].set_title("B. Gradient with crowding, paper's field directions"); ax[1, 0].legend(fontsize=8)

    for Aval, col in [(0, "tab:gray"), (30, "tab:green")]:
        ax[1, 1].plot(C[f"ts_{Aval}"], C[f"pol_{Aval}"], color=col, label=f"alignment {Aval}/s")
    ax[1, 1].axvspan(T_ON, T_OFF, color="k", alpha=0.1, label="drive off")
    ax[1, 1].axhline(0, c="k", lw=0.5)
    ax[1, 1].set_xlabel("time [s]"); ax[1, 1].set_ylabel("vortex order (+1 all CCW, -1 all CW)")
    ax[1, 1].set_title("C. Quadratic trap: does one direction win?"); ax[1, 1].legend(fontsize=8)

    Xc, Pc = C["X_30"], C["P_30"]
    vx, vy = np.sin(Pc), -np.cos(Pc)
    ccw = (Xc[:, 0] * vy - Xc[:, 1] * vx) > 0
    ax[1, 2].quiver(Xc[:, 0] * 1e6, Xc[:, 1] * 1e6, vx, vy, color=np.where(ccw, "tab:red", "tab:blue"),
                    scale=40, width=0.004)
    ax[1, 2].set_aspect("equal"); ax[1, 2].set_xlabel("x [um]")
    ax[1, 2].set_title("C. Trap before pause, aligned (red CCW, blue CW)")
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "stage4_many_rollers.png"), dpi=140)
    print("figure written to", HERE)


if __name__ == "__main__":
    {"A": part_A, "B": part_B, "C": part_C, "plot": plot}[sys.argv[1]]()
