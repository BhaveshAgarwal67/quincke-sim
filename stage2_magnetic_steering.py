"""
Stage 2: steering Quincke rollers with a uniform in-plane magnetic field.

What the paper reports (Reyes Garza et al., Sci. Adv. 2023):
  * the rollers' spin axes line up with an in-plane field, so they roll at
    right angles to it;
  * with a ~11 mT field they follow a rotating field and make 90 degree turns
    "at least down to 200 ms";
  * stepping the field by 90 degrees repeatedly draws squares whose side grows
    with the wait time between steps (their Fig. 4C).

What we add to stage 1 (see quincke_core.py and NOTES.md):
  * a body-fixed magnetic easy axis n that turns with the particle,
  * a torque alpha m(B) B (n.b)(n x b) pulling n toward the field direction b,
  * a separate (smaller) drag for spin about the vertical axis.
The anisotropy strength alpha is not in the paper, so part 1 scans it.

Run:  python3 stage2_magnetic_steering.py     (writes stage2_*.png here, ~3 minutes)
"""
import os
import multiprocessing as mp
import numpy as np
import quincke_core as q

OUT = os.path.dirname(os.path.abspath(__file__))
B0 = 0.011                       # field strength used in the paper's steering [T]
R_FIELD = 1.4                    # E / E_Q used throughout this stage
E = R_FIELD * q.E_Q_measured
NO_FORCE = lambda pos, t: np.zeros_like(pos)


def uniform_field(angle_of_t):
    """In-plane field of strength B0 pointing at angle_of_t(t) radians."""
    def field(pos, t):
        th = angle_of_t(t)
        return np.tile([B0 * np.cos(th), B0 * np.sin(th), 0.0], (len(pos), 1))
    return field


def run(N, t_end, field, alpha, rng, n_mode="random", dt=None, P=None, n=None, record_every=10):
    """Integrate N rollers; returns times, positions and spin vectors (subsampled)."""
    dt = dt or q.tau / 40
    if P is None:
        P, n, pos = q.initial_state(N, E, rng, n_mode)
    else:
        pos = np.zeros((N, 3))
    ts, xs, Oms = [], [], []
    t = 0.0
    for i in range(int(round(t_end / dt))):
        P, n, pos, Om = q.rk4_step(P, n, pos, t, dt, E, field, NO_FORCE, alpha)
        t += dt
        if i % record_every == 0:
            ts.append(t); xs.append(pos.copy()); Oms.append(Om.copy())
    return np.array(ts), np.array(xs), np.array(Oms), P, n


def axis_angle_to_x(Om):
    """Angle between the in-plane spin axis and the x axis, folded to 0..90 degrees."""
    ang = np.degrees(np.arctan2(Om[..., 1], Om[..., 0])) % 180
    return np.minimum(ang, 180 - ang)


def heading(xs, k):
    """Direction of travel (radians) from consecutive recorded positions."""
    d = xs[1:, k, :2] - xs[:-1, k, :2]
    return np.unwrap(np.arctan2(d[:, 1], d[:, 0]))


def square_path(T):
    """Path [um] of one roller while the field turns 90 deg (over 30 ms) every T seconds."""
    def ang(t):
        k = np.floor(t / T)
        return (k + np.clip((t - k * T) / 0.03, 0, 1)) * np.pi / 2
    _, xs, _, _, _ = run(1, 4 * T + 0.1, uniform_field(ang), q.alpha_aniso,
                         np.random.default_rng(7), n_mode="x", record_every=20)
    return xs[:, 0, :2] * 1e6


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    print(q.summary())

    # ---------- Part 1: how strong must the anisotropy be for the spin axis to lock to B?
    alphas = [0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.2, 0.5]
    locked = []
    field_x = uniform_field(lambda t: 0.0)
    for al in alphas:
        _, _, Oms, _, _ = run(40, 2.0, field_x, al, np.random.default_rng(2))
        frac = np.mean(axis_angle_to_x(Oms[-1]) < 5)
        locked.append(frac)
        print(f"alpha={al:5.2f}: fraction with spin axis within 5 deg of B = {frac:.2f}")

    # ---------- Part 2: turn time after a 90 degree field step, and with a 200 ms ramp
    alpha_nom = q.alpha_aniso
    turn = {}
    # Note: an easy axis has no head or tail, so an instant 90 deg jump leaves it
    # exactly halfway between turning left and right, and the turn direction is
    # random. Rotating the field (as the paper's spinning magnets do) fixes the
    # sense of the turn, so both cases below rotate the field over a finite time.
    for label, ang in [("90 deg over 20 ms", lambda t: np.clip((t - 0.2) / 0.02, 0, 1) * np.pi / 2),
                       ("90 deg over 200 ms", lambda t: np.clip((t - 0.2) / 0.2, 0, 1) * np.pi / 2)]:
        ts, xs, Oms, _, _ = run(1, 0.8, uniform_field(ang), alpha_nom,
                                np.random.default_rng(5), n_mode="x", record_every=4)
        h = heading(xs, 0)
        h = h - h[np.searchsorted(ts, 0.19)]
        turn[label] = (ts[1:], np.degrees(np.abs(h)))
        after = ts[1:] > 0.2
        t90 = ts[1:][after][np.argmax(np.degrees(np.abs(h[after])) > 81)] - 0.2
        print(f"{label}: heading reaches 90% of the turn {t90*1e3:.0f} ms after the field starts moving")

    # ---------- Part 3: a square path, field turned by 90 degrees (over 30 ms) every T_wait
    # Same wait times as the paper's Fig. 4C. Path lengths there, read off by eye:
    paper_T, paper_L = [1.5, 2.0, 2.5, 3.0], [420, 515, 695, 770]
    with mp.Pool(4) as pool:
        squares = dict(zip(paper_T, pool.map(square_path, paper_T)))
    for T_wait, L_paper in zip(paper_T, paper_L):
        xy = squares[T_wait]
        L = np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1)) * 4 * T_wait / (4 * T_wait + 0.1)
        print(f"square, T={T_wait} s: path length {L:.0f} um (paper Fig. 4C about {L_paper})")
    v = q.steady_speed(E)
    print(f"steady speed at E/E_Q={R_FIELD}: {v*1e6:.0f} um/s, so side ~ v*T_wait")

    # ---------- figures
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].semilogx(alphas, locked, "o-", color="tab:purple")
    ax[0].axvline(alpha_nom, ls="--", c="gray", label=f"value used below ({alpha_nom})")
    ax[0].set_xlabel("anisotropy strength alpha (fraction of m B)")
    ax[0].set_ylabel("fraction of rollers with spin axis along B")
    ax[0].set_title("Does the field grab the spin axis? (B = 11 mT)")
    ax[0].legend(fontsize=8)
    for label, (t, h) in turn.items():
        keep = t > 0.1                    # skip the start-up from rest
        ax[1].plot(t[keep] * 1e3, h[keep], label=label)
    ax[1].axvline(200, ls=":", c="gray")
    ax[1].set_xlabel("time [ms]"); ax[1].set_ylabel("change in heading [deg]")
    ax[1].set_title("Turning after the field rotates by 90 deg"); ax[1].legend(fontsize=8)
    for T_wait, xy in squares.items():
        ax[2].plot(xy[:, 0], xy[:, 1], label=f"step every {T_wait} s")
        ax[2].plot(xy[0, 0], xy[0, 1], "ko", ms=3)
    ax[2].set_aspect("equal"); ax[2].set_xlabel("x [um]"); ax[2].set_ylabel("y [um]")
    ax[2].set_title("Field turned 90 deg every T: squares (cf. paper Fig. 4C)"); ax[2].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "stage2_magnetic_steering.png"), dpi=150)
    print("figure written to", OUT)


if __name__ == "__main__":
    main()
