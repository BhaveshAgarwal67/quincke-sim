"""
Stage 8: does a crowd of twitching beads turn itself into a vortex?

The quadratic trap of stages 3, 4 and 6, but every bead now has its own surface charge
(crowd_model.py), so rolling and twitching are results, not rules. Beads turn each other
through the oil. `coupling` multiplies the estimated strength of that and is scanned.
Compared with the paper's Fig. 3H, I: drive on 5 s, off 5 s; a vortex forms in under about
a second each time and turns the opposite way after every restart.

Run:  python3 stage8_vortex.py [scan|restart|controls|plot]     (no argument: all)
Times, all three at once on 13 processes: about 20 to 30 min each.
"""
import os
import sys
import time
import multiprocessing as mp
import numpy as np
import quincke_core as q
import interactions as it
import stage4_many_rollers as s4
import stage5_chain_tuning as s5
from crowd_model import Crowd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = lambda name: os.path.join(HERE, "stage4_data", f"stage8_{name}.npz")
WORKERS = int(os.environ.get("STAGE8_WORKERS", min(12, mp.cpu_count())))
CHUNK = 0.1                                         # s between records


def trap_case(a):
    """a: dict(c coupling, seed, on, off, cycles, and optionally e, n, dt, start, flow, kw for Crowd)."""
    e, n, dt = a.get("e", 1.2) * 1e6, a.get("n", 300), a.get("dt", s4.DT)
    rng = np.random.default_rng(a["seed"])
    inter = it.Interactions(e, 0.3 * q.gamma_t / dt, inplane=s5.INPLANE, k_spin=s5.K_SPIN)
    side = 500e-6 * np.sqrt(n / 300)
    pos = s4.grid_start(n, side, side, rng, x0=-side / 2, y0=-side / 2)
    psi = rng.uniform(0, 2 * np.pi, n)
    cr = Crowd(n, e, dt, np.random.default_rng(1000 + a["seed"]), coupling=a["c"], **a.get("kw", {}))
    if a.get("start") == "rolling":                  # as after a slow ramp: every bead rolls, random sense
        cr.q[:] = cr.roll_state
    inner, acc = cr.step, []

    def step(p, s, drive=True):                      # also keep the mean spin over each record
        out = inner(p, s, drive)
        acc.append(out.copy())
        return out
    cr.step = step
    T, swirl, order, rolling, on = [], [], [], [], []
    k = int(round(CHUNK / dt))
    for cyc in range(a["cycles"]):
        for drive, span in ((True, a["on"]), (False, a["off"])):
            for _ in range(int(round(span / CHUNK))):
                old = pos.copy(); acc.clear()
                _, X, P = it.run(pos, psi, CHUNK, dt, e, s4.trap_field, s4.trap_force, inter,
                                 record_every=k, on=lambda t: drive, twitch=cr)
                pos, psi = X[-1], P[-1]
                S = np.array(acc); mean, size = S.mean(0), np.abs(S).mean(0) + 1e-9
                mid, d = 0.5 * (pos + old), (pos - old) / CHUNK
                r = np.linalg.norm(mid[:, :2], axis=1) + 1e-9
                tang = (mid[:, 0] * -np.cos(psi) - mid[:, 1] * np.sin(psi)) / r     # rolls counter-clockwise?
                T.append(len(T) * CHUNK + CHUNK / 2); on.append(drive)
                swirl.append(np.mean((mid[:, 0] * d[:, 1] - mid[:, 1] * d[:, 0]) / r) * 1e6)
                order.append(np.mean(mean * tang)); rolling.append(np.mean(np.abs(mean) / size > 0.5) if drive else 0)
                if drive:
                    last = pos.copy(), mean * tang
    return dict(t=np.array(T), swirl=np.array(swirl), order=np.array(order), rolling=np.array(rolling),
                on=np.array(on), X=pos,
                X_on=last[0], sense=last[1])          # places and rolling sense at the end of the last drive-on spell


def run_all(name, cases):
    t0 = time.time()
    with mp.Pool(WORKERS) as pool:
        res = [None] * len(cases)
        for k, r in pool.imap_unordered(_job, list(enumerate(cases)), chunksize=1):
            res[k] = r
    out = {}
    for k, (a, r) in enumerate(zip(cases, res)):
        out[f"case{k}"] = repr(a)
        out.update({f"{key}{k}": v for key, v in r.items()})
    np.savez(DATA(name), n=len(cases), **out)
    print(f"[{name}: {time.time()-t0:.0f} s]", flush=True)
    return res


def _job(ka):
    return ka[0], trap_case(ka[1])


def late(r, span=0.5):
    """Order (+1 all rolling counter-clockwise), rolling share and swirl over the last `span` s."""
    m = int(span / CHUNK)
    return r["order"][-m:].mean(), r["rolling"][-m:].mean(), r["swirl"][-m:].mean()


SCAN_C, SCAN_SEEDS = [1.0, 1.25, 1.5, 1.75, 2.0, 3.0, 4.0, 6.0], range(6)


def table(rows, res, per):
    for k, label in enumerate(rows):
        L = np.array([late(r) for r in res[k * per:(k + 1) * per]])
        print(f"{label:34s} rolling {100*L[:,1].mean():3.0f}%  order {np.round(L[:,0],2)}  |swirl| {np.round(abs(L[:,2]))} um/s", flush=True)


def scan():
    res = run_all("scan", [dict(c=c, seed=s, on=2.5, off=0, cycles=1) for c in SCAN_C for s in SCAN_SEEDS])
    table([f"coupling {c}" for c in SCAN_C], res, len(SCAN_SEEDS))


def restart():
    cases = [dict(c=c, seed=s, on=2.0, off=1.5, cycles=6) for c in (2.0, 3.0) for s in range(20, 24)]
    for a, r in zip(cases, run_all("restart", cases)):
        o = r["order"].reshape(6, -1)[:, 15:20].mean(1)
        print(f"coupling {a['c']}, start {a['seed']}: order in each drive-on spell {np.round(o, 2)}", flush=True)


CONTROLS = [("even charging, coupling 0", dict(c=0.0, kw=dict(profile="even"))),
            ("even charging, coupling 1", dict(c=1.0, kw=dict(profile="even"))),
            ("even charging, coupling 3", dict(c=3.0, kw=dict(profile="even"))),
            ("all rolling at start, coupling 0", dict(c=0.0, start="rolling")),
            ("all rolling at start, coupling 1", dict(c=1.0, start="rolling")),
            ("nearest neighbours only, coupling 3", dict(c=3.0, kw=dict(r_cut=3.0))),
            ("coupling 3, half time step", dict(c=3.0, dt=s4.DT / 2)),
            ("coupling 3, 1.6 V/um", dict(c=3.0, e=1.6)),
            ("coupling 3, 100 beads", dict(c=3.0, n=100)),
            ("coupling 3, 600 beads", dict(c=3.0, n=600))]


def controls():
    res = run_all("controls", [dict(seed=s, on=2.0, off=0, cycles=1, **kw) for _, kw in CONTROLS for s in range(4)])
    table([n for n, _ in CONTROLS], res, 4)


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S, R, C = (np.load(DATA(n)) for n in ("scan", "restart", "controls"))
    fig, ax = plt.subplots(2, 2, figsize=(13, 10))
    m = len(SCAN_SEEDS)
    val = np.array([[abs(S[f"order{k}"][-5:].mean()), S[f"rolling{k}"][-5:].mean()] for k in range(int(S["n"]))])
    val = val.reshape(len(SCAN_C), m, 2)
    ax[0, 0].plot(SCAN_C, val[..., 1].mean(1), "s-", color="tab:orange", label="share of beads rolling (mean)")
    ax[0, 0].plot(np.repeat(SCAN_C, m), val[..., 0].ravel(), "o", color="tab:blue", alpha=0.6,
                  label="net direction, one dot per start")
    ax[0, 0].axvline(1, color="k", ls=":", label="flow estimate")
    ax[0, 0].set_xlabel("push between neighbours / flow estimate"); ax[0, 0].set_ylabel("0 = none, 1 = whole crowd")
    ax[0, 0].set_title("1.2 V/um, 300 beads, 2.5 s after switch-on"); ax[0, 0].legend(fontsize=9)
    k = int(np.argmax([abs(S[f"order{k}"][-1]) if eval(str(S[f"case{k}"]))["c"] == 2.0 else 0 for k in range(int(S["n"]))]))
    X, s = S[f"X_on{k}"][:, :2] * 1e6, S[f"sense{k}"]
    r = np.linalg.norm(X, axis=1)[:, None] + 1e-9
    v = s[:, None] * np.c_[-X[:, 1], X[:, 0]] / r
    ax[0, 1].quiver(X[:, 0], X[:, 1], v[:, 0], v[:, 1], scale=35, width=0.004,
                    color=np.where(s > 0, "tab:red", "tab:blue"))
    ax[0, 1].set_aspect("equal"); ax[0, 1].set_xlabel("[um]")
    ax[0, 1].set_title("A full vortex, push 2x the estimate (arrows: rolling direction)")
    for k in range(int(R["n"])):
        a = eval(str(R[f"case{k}"]))
        if a["c"] == 2.0:
            ax[1, 0].plot(R[f"t{k}"], R[f"order{k}"] + 3 * (a["seed"] - 20), lw=1.3)
            ax[1, 0].axhline(3 * (a["seed"] - 20), color="k", lw=0.5)
    for c in range(6):
        ax[1, 0].axvspan(3.5 * c, 3.5 * c + 2, color="tab:green", alpha=0.15)
    ax[1, 0].set_yticks([0, 3, 6, 9], [f"start {i}" for i in range(1, 5)])
    ax[1, 0].set_xlabel("time [s] (green: drive on)"); ax[1, 0].set_title("Direction after each restart, push 2x (up: counter-clockwise)")
    v = np.array([abs(C[f"order{k}"][-5:].mean()) for k in range(int(C["n"]))]).reshape(-1, 4)
    names = ["standard, coupling 3 (6 starts)"] + [n for n, _ in CONTROLS]
    rows = [val[SCAN_C.index(3.0), :, 0]] + list(v)
    for i, y in enumerate(rows):
        ax[1, 1].plot(y, [i] * len(y), "o", color="tab:green" if i == 0 else "tab:blue", alpha=0.6)
    ax[1, 1].set_yticks(range(len(names)), names); ax[1, 1].invert_yaxis()
    ax[1, 1].set_xlabel("net direction (1 = full vortex), one dot per start"); ax[1, 1].set_title("Controls")
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "stage8_vortex.png"), dpi=120)


if __name__ == "__main__":
    for name in sys.argv[1:] or ["scan", "restart", "controls", "plot"]:
        {"scan": scan, "restart": restart, "controls": controls, "plot": plot}[name]()
