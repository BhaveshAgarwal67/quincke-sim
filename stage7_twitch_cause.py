"""
Stage 7: does twitching start by itself, from uneven charging near the electrode?

One bead, using electrode_model.py (the mechanism of the paper's ref. 33). Bead and oil values
come from quincke_core.py. Nothing is fitted; the charging profile s(z), the gap under the
bead and the wall drag are guesses, so their effect is scanned.
  check : compare with exact theory and with the numbers ref. 33 reports
  main  : spin and oscillation against drive, for four charging profiles
  both  : slowly raise, then lower the drive, to see if rolling and twitching can coexist
  sens  : drive at which twitching starts, for other gaps, drags and permittivities
  knock : at 1.2 V/um, how large a disturbance turns rolling into twitching, or back?
  push  : at 1.2 V/um, how much outside push gives a twitching bead net rolling?

Run:  python3 stage7_twitch_cause.py [check|main|both|sens|knock|push|plot]   (no argument: all, about 6 min on 12 cores)
"""
import os
import sys
import multiprocessing as mp
import numpy as np
from scipy.optimize import brentq
import quincke_core as q
from electrode_model import Roller, describe

HERE = os.path.dirname(os.path.abspath(__file__))
FILE = os.path.join(HERE, "stage4_data", "stage7.npz")
E_U = np.sqrt(q.mu * q.sigma_m) / q.eps_m          # field unit [V/m]
T_U = q.eps_m / q.sigma_m                          # time unit [s]
HZ = 1 / (2 * np.pi * T_U)                         # model rate -> Hz
CELL = 29.7e-6 / q.a                               # cell height of Fig. 1C, in units of a
WORKERS = min(12, mp.cpu_count())


def layer(E):
    """Ion-starved layer thickness / a: e mu_ion E eps/sigma, for 1.7 nm micelles (ref. 33)."""
    return 1.602e-19 / (6 * np.pi * q.mu * 1.7e-9) * E * q.eps_m / q.sigma_m / q.a


def bead(name, E, gap=0.1, fr=None, S=None, lmax=10):
    """even: s = 1.  linear: ref. 33's choice, s = z/(2a + gap).  layer: s = z/l up to 1,
    with l from layer(E).  '2' adds the top electrode of the paper's 29.7 um cell."""
    ell = layer(E)
    prof = {"even": None, "linear": lambda z: z / (2 + gap), "linear2": lambda z: z / (2 + gap),
            "layer": lambda z: z / ell, "layer2": lambda z: np.minimum(z, CELL - z) / ell}[name]
    return Roller(S or q.S, gap, fr or 1.45, prof, CELL if name.endswith("2") else None, lmax)


def check():
    r = Roller(1.5, fr=1.0, wall=False, lmax=4)
    Ec, tau = np.sqrt(8 / 4.5), 1.75
    Om = abs(r.run(3 * Ec, 80)[1][-1]) * tau
    print(f"no wall: threshold {brentq(r.growth, Ec/2, 2*Ec)/Ec:.6f} (exact 1), spin at 3 E_c {Om:.5f} (exact {8**.5:.5f})")
    r = Roller(1.5, 0.1, 1.45, lambda z: z / 2.1)
    kinds = [(x, describe(*r.run(x * Ec, 150)[:3])) for x in (3.6, 3.7, 3.8, 5.3)]
    print("ref. 33 bead (they report: twitching from 3.7 E_c, swing about 200 deg, omega tau about 1.35 at 5.3):")
    for x, d in kinds:
        print(f"   {x} E_c: {d['kind']}, swing {d['swing']:.0f} deg, omega tau {d['w']*tau:.2f}")


NAMES = ["even", "linear", "linear2", "layer", "layer2"]
E_MAIN = np.array([.3, .4, .5, .6, .67, .76, .84, .88, .93, .97, 1.01, 1.05, 1.1, 1.2, 1.4, 1.5, 1.6, 1.75, 1.9, 2.1, 2.3])


def main_job(a):
    name, e = a
    d = describe(*bead(name, e * 1e6).run(e * 1e6 / E_U, 250)[:3])
    return d["mean"] * HZ, d["w"] * HZ, d["net"], d["kind"] == "reversing"


def main():
    with mp.Pool(WORKERS) as pool:
        res = np.array(pool.map(main_job, [(n, e) for n in NAMES for e in E_MAIN]), float).reshape(len(NAMES), -1, 4)
    for n, R in zip(NAMES, res):
        k = np.nonzero(R[:, 3])[0]
        th = brentq(lambda e: bead(n, e * 1e6).growth(e * 1e6 / E_U), 0.15, 0.8)
        print(f"{n:8s}: starts spinning at {th:.2f} V/um; " + (f"twitches from {E_MAIN[k[0]-1]:.2f}-{E_MAIN[k[0]]:.2f} V/um, "
              f"at {R[k[0],1]:.0f} Hz there" if len(k) else "never twitches"))
    return {"main": res}


def limits_job(a):
    """Follow each kind of motion slowly in drive, with a small knock at every step.

    Returns the lowest drive where twitching survives (coming down from 2.5 V/um) and the
    highest where rolling survives (going up from 0.5). nan = not found up to 2.5 / still rolling at 4.
    """
    label, name, kw = a
    r, rng = bead(name, 1e6, **kw), np.random.default_rng(1)      # these profiles do not depend on E

    def follow(Es, wanted, first):
        y, last = first, np.nan
        for e in Es:
            E = e * 1e6 / E_U
            t, Om, th, y = r.run(E, 250 if y is None else 100, y, n_out=3000)
            if (describe(t, Om, th)["kind"] == "reversing") != wanted:
                return last, False
            last, y = e, y.copy()
            y[:-1] += 1e-2 * E * rng.standard_normal(r.n)
        return last, True
    low, _ = follow(np.arange(2.5, 0.39, -0.05), True, None)
    high, still = follow(np.arange(0.5, 4.01, 0.1), False, None)
    return label, low, np.nan if still else high


def both():
    with mp.Pool(WORKERS) as pool:
        lim = pool.map(limits_job, [(n, n, {}) for n in ("linear", "linear2")])
        Es = [0.84, 0.93, 1.01, 1.1, 1.2, 1.6]
        st = np.array(pool.map(start_job, [(e, s) for e in Es for s in range(24)], chunksize=2)).reshape(len(Es), 24)
    for n, low, high in lim:
        print(f"{n:8s}: twitching survives down to {low:.2f} V/um, rolling survives up to {high:.1f} (nan: beyond 4)")
    print("both electrodes, 24 random starts from rest, share that twitches: "
          + ", ".join(f"{e} V/um {100*x:.0f}%" for e, x in zip(Es, st.mean(1))))
    return {"starts": st.mean(1), "starts_E": Es}


def start_job(a):
    e, seed = a
    return describe(*bead("linear2", e * 1e6).run(e * 1e6 / E_U, 200, seed=seed)[:3])["kind"] == "reversing"


KNOCKS = np.array([.05, .1, .2, .3, .5, .8])


def knock_job(a):
    """At 1.2 V/um: does a bead change its kind of motion after its surface charge is knocked
    at random (size relative to the charge itself), or after a push that lasts 50 ms?"""
    state, kind, size, seed = a
    r, E, rng = bead("linear2", 1.2e6), 1.2e6 / E_U, np.random.default_rng(seed)
    y = None
    if state == "rolling":                                        # start gently, then raise the drive
        for e in (0.6, 0.8, 1.0, 1.2):
            y = r.run(e * 1e6 / E_U, 60, y, n_out=500)[3]
    else:
        y = r.run(E, 100 + 3 * rng.random(), None, n_out=500, seed=seed)[3]
    if kind == "knock":
        v = rng.standard_normal(r.n) / (1 + r.l)                   # mostly large-scale charge
        y[:-1] += size * np.linalg.norm(y[:-1]) * v / np.linalg.norm(v)
    else:
        r.push = size * 2 * np.pi * T_U                            # size in Hz
        y = r.run(E, 0.050 / T_U, y, n_out=500)[3]
        r.push = 0.0
    return describe(*r.run(E, 150, y, n_out=3000)[:3])["kind"] == "reversing"


def knock():
    pushes = [8, 16, 24, 32, 48]
    cases = [(st, "knock", k, s) for st in ("rolling", "twitching") for k in KNOCKS for s in range(8)]
    cases += [("twitching", "push", p, s) for p in pushes for s in range(8)]
    with mp.Pool(WORKERS) as pool:
        res = np.array(pool.map(knock_job, cases, chunksize=2)).reshape(-1, 8).mean(1) * 100
    n = len(KNOCKS)
    f = lambda xs, r: ", ".join(f"{x:g}: {v:.0f}%" for x, v in zip(xs, r))
    print("1.2 V/um, both electrodes, 8 tries each")
    print("  rolling bead, knock size -> now twitches:   " + f(KNOCKS, res[:n]))
    print("  twitching bead, knock size -> now rolls:    " + f(KNOCKS, 100 - res[n:2 * n]))
    print("  twitching bead, 50 ms push [Hz] -> rolls after it ends: " + f(pushes, 100 - res[2 * n:]))


def sens():
    cases = [("standard", {}), ("gap 0.03 a", dict(gap=0.03)), ("gap 0.2 a", dict(gap=0.2)), ("gap 0.3 a", dict(gap=0.3)),
             ("wall drag 1.2", dict(fr=1.2)), ("wall drag 2", dict(fr=2.0)), ("wall drag 6.2", dict(fr=6.16)),
             ("S = 1.7", dict(S=1.7)), ("S = 2.3", dict(S=2.3)), ("finer (lmax 14)", dict(lmax=14))]
    with mp.Pool(len(cases)) as pool:
        for label, low, high in pool.imap(limits_job, [(l, "linear2", k) for l, k in cases]):
            print(f"both electrodes, {label:16s}: twitching from {low:.2f} V/um, rolling up to {high:.1f}", flush=True)


PUSH = np.array([0, .02, .05, .1, .15, .2, .3, .4, .5, .7])


def push_job(a):
    name, p = a
    e = 1.2e6
    r = bead(name, e)
    r.push = p * np.sqrt((e / q.E_Q_measured) ** 2 - 1) / q.tau * T_U      # share of the ordinary Quincke spin
    t, Om, th, _ = r.run(e / E_U, 400)
    k = t > 200
    return Om[k].mean() * HZ, describe(t, Om, th)["kind"] == "reversing"


def push():
    names = ("linear", "linear2")
    with mp.Pool(WORKERS) as pool:
        res = np.array(pool.map(push_job, [(n, p) for n in names for p in PUSH]), float).reshape(2, -1, 2)
    unit = np.sqrt(4 - 1) / (2 * np.pi * q.tau)
    for n, R in zip(names, res):
        print(f"1.2 V/um, {n}: outside push [Hz] -> net spin [Hz] (* = still reversing): "
              + ", ".join(f"{p*unit:.1f}->{v:.1f}{'*' if k else ''}" for p, (v, k) in zip(PUSH, R)))
    return {"push": res, "push_x": PUSH * unit}


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    D = np.load(FILE)
    lab = {"even": "even charging", "linear": "uneven (ref. 33 profile)", "linear2": "uneven, both electrodes",
           "layer": "uneven, thin layer", "layer2": "thin layer, both electrodes"}
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.6))
    for e, c in ((0.84, "tab:blue"), (1.2, "tab:red")):
        t, Om, th, _ = bead("linear2", e * 1e6).run(e * 1e6 / E_U, 90)
        ax[0].plot(t * T_U * 1e3, np.sign(th[-1] - th[0]) * np.degrees(th - th[0]) / 360, color=c, label=f"{e} V/um")
    ax[0].set_xlabel("time [ms]"); ax[0].set_ylabel("turns rolled")
    ax[0].set_title("One bead, both electrodes: rolls, then twitches"); ax[0].legend()
    for i, n in enumerate(NAMES):
        R = D["main"][i]
        ax[1].plot(E_MAIN, R[:, 0], "-", color=f"C{i}", label=lab[n])
        k = R[:, 3] > 0
        ax[1].plot(E_MAIN[k], R[k, 0], "o", color=f"C{i}")
        if k.any():
            ax[2].plot(E_MAIN[k], R[k, 1], "o-", color=f"C{i}", label=lab[n])
    ax[1].axvline(1.02, color="k", ls="--", lw=1); ax[1].text(1.03, 330, "paper: twitching", fontsize=8)
    ax[1].axvline(0.6, color="k", ls=":", lw=1); ax[1].text(0.61, 300, "paper: start", fontsize=8)
    ax[1].set_xlabel("drive [V/um]"); ax[1].set_ylabel("mean spin speed [Hz]")
    ax[1].set_title("Dots: twitching"); ax[1].legend(fontsize=7)
    ee = np.linspace(1, 2.3, 20)
    ax[2].plot(ee, 0.09 * ee * 1e6 / q.E_Q_bulk / q.tau / 6.283, "k--", label="ref. 33 measured rule")
    ax[2].set_ylim(0); ax[2].set_xlabel("drive [V/um]"); ax[2].set_ylabel("twitching frequency [Hz]")
    ax[2].set_title("Frequency"); ax[2].legend(fontsize=7)
    for R, c, n in zip(D["push"], ("C1", "C2"), ("linear", "linear2")):
        ax[3].plot(D["push_x"], R[:, 0], "-", color=c, label=lab[n])
        k = R[:, 1] > 0
        ax[3].plot(D["push_x"][k], R[k, 0], "o", color=c)
    ax[3].plot(D["push_x"], D["push_x"], "k:", label="net spin = push")
    ax[3].set_xlabel("outside push [Hz]"); ax[3].set_ylabel("net spin [Hz]")
    ax[3].set_title("1.2 V/um: pushed bead (dots: still reversing)"); ax[3].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(HERE, "stage7_twitch_cause.png"), dpi=120)


if __name__ == "__main__":
    for name in sys.argv[1:] or ["check", "main", "both", "sens", "knock", "push", "plot"]:
        new = {"check": check, "main": main, "both": both, "sens": sens, "knock": knock, "push": push, "plot": plot}[name]()
        if new:                                      # keep the results of the other parts
            old = dict(np.load(FILE)) if os.path.exists(FILE) else {}
            np.savez(FILE, **{**old, **new})
