"""
Stage 1: a single Quincke roller (custom simulator, NumPy only for the physics).

Paper: Reyes Garza et al., "Magnetic Quincke rollers with tunable single-particle
dynamics and collective states", Sci. Adv. 2023, doi 10.1126/sciadv.adh2522.

Model (standard Quincke electrorotation, overdamped, no inertia):
  dP/dt = Omega x (P - chi_inf E) - (P - chi_0 E) / tau      (Maxwell-Wagner dipole relaxation)
  zeta * Omega = P x E                                        (torque balance)
  v = f_slip * a * (Omega x z_hat)                            (rolling on the bottom electrode)
with chi = 4 pi eps_m a^3 K and Clausius-Mossotti factors
  K_inf = (S-1)/(S+2),  K_0 = (R-1)/(R+2),  S = eps_p/eps_m,  R = sigma_p/sigma_m.
This gives the textbook results (e.g. Pradillo, Karani, Vlahovska, arXiv 1907.09308):
  tau = (eps_m/sigma_m)(S+2)/(R+2)
  E_Q^2 = 2 sigma_m mu (R+2)^2 / (3 eps_m^2 (S-R))       (bulk threshold)
  Omega = (1/tau) sqrt(E^2/E_Q^2 - 1)                      (above threshold)

From the paper: diameter 21.6 um, sigma_m ~ 1e-8 S/m, measured E_Q ~ 0.6 V/um,
speed rises for E/E_Q in 1..1.7, "twitching" above ~1.7.
Assumed (not in the paper, flagged): dodecane viscosity 1.34 mPa s and relative
permittivity 2.0, silica relative permittivity 3.9 and conductivity ~0. The slip
factor is fitted to the speeds in the paper's Fig. 1C. The bulk formula gives a lower threshold than measured, because the
wall adds rotational drag; one factor kappa on the drag absorbs this so that E_Q = 0.6 V/um.

Run:  python3 stage1_single_roller.py      (writes PNG figures next to this file)
"""
import os
import numpy as np
import quincke_core as q

EPS0 = 8.854e-12
OUT = os.path.dirname(os.path.abspath(__file__))

# ---------------- parameters ----------------
a = 21.6e-6 / 2            # radius [m]            (paper)
sigma_m = 1e-8             # medium conductivity    (paper)
E_Q_measured = 0.6e6       # threshold [V/m]        (paper)
mu = 1.34e-3               # viscosity [Pa s]       (assumed, n-dodecane)
eps_m = 2.0 * EPS0         # medium permittivity    (assumed)
S = 3.9 / 2.0              # eps_p/eps_m            (assumed, silica)
R = 0.0                    # sigma_p/sigma_m        (assumed, insulating silica)
kT = 4.11e-21              # thermal energy [J]

tau = (eps_m / sigma_m) * (S + 2) / (R + 2)
E_Q_bulk = np.sqrt(2 * sigma_m * mu * (R + 2) ** 2 / (3 * eps_m ** 2 * (S - R)))
kappa = (E_Q_measured / E_Q_bulk) ** 2          # wall drag factor so threshold matches paper
zeta = kappa * 8 * np.pi * mu * a ** 3          # effective rotational drag [N m s]
K_inf, K_0 = (S - 1) / (S + 2), (R - 1) / (R + 2)
chi_inf, chi_0 = 4 * np.pi * eps_m * a ** 3 * K_inf, 4 * np.pi * eps_m * a ** 3 * K_0
f_slip = q.f_slip         # fitted to the paper's Fig. 1C speeds, see quincke_core.py
E_Q_model = np.sqrt(zeta / (tau * (chi_inf - chi_0)))   # threshold the ODE should show
z_hat = np.array([0.0, 0.0, 1.0])


def rhs(P, E):
    Evec = E * z_hat
    Om = np.cross(P, Evec) / zeta
    dP = np.cross(Om, P - chi_inf * Evec) - (P - chi_0 * Evec) / tau
    return dP, Om


def simulate(E, t_end=0.3, dt=None, rng=None, P0=None, brownian=False):
    """RK4 for the dipole; rolling velocity from Omega; optional rotational noise."""
    dt = dt or tau / 50
    n = int(t_end / dt)
    rng = rng or np.random.default_rng(0)
    if P0 is None:   # start at the static state plus a tiny random tilt
        P = chi_0 * E * z_hat + 1e-3 * abs(chi_0 * E) * rng.standard_normal(3)
    else:
        P = P0.copy()
    pos = np.zeros(3)
    ts, Oms, xs = np.empty(n), np.empty((n, 3)), np.empty((n, 3))
    Dr = kT / zeta
    for i in range(n):
        k1, Om = rhs(P, E)
        k2, _ = rhs(P + 0.5 * dt * k1, E)
        k3, _ = rhs(P + 0.5 * dt * k2, E)
        k4, _ = rhs(P + dt * k3, E)
        P = P + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if brownian:   # random rotation of the dipole about z (rolling direction diffuses)
            ang = np.sqrt(2 * Dr * dt) * rng.standard_normal()
            c, s = np.cos(ang), np.sin(ang)
            P[:2] = [c * P[0] - s * P[1], s * P[0] + c * P[1]]
        v = f_slip * a * np.cross(Om, z_hat)
        pos = pos + v * dt
        ts[i], Oms[i], xs[i] = (i + 1) * dt, Om, pos
    return ts, Oms, xs


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    print(f"tau (Maxwell-Wagner) = {tau*1e3:.2f} ms")
    print(f"E_Q bulk formula     = {E_Q_bulk/1e6:.3f} V/um  (paper measures 0.6)")
    print(f"wall drag factor     = {kappa:.2f}")
    print(f"E_Q in the model     = {E_Q_model/1e6:.3f} V/um")
    print(f"slip factor f        = {f_slip:.3f}")

    # 1) sweep E/E_Q: simulated steady spin and speed vs the analytic curve
    ratios = np.linspace(0.6, 2.0, 29)
    sim_Om, sim_v = [], []
    for r in ratios:
        # growth slows near threshold (critical slowing down), so run longer there
        t_end = 40 * tau if r <= 1 else min(40 * tau + 30 * tau / (r ** 2 - 1), 3000 * tau)
        ts, Oms, xs = simulate(r * E_Q_measured, t_end=t_end, dt=tau / 20)
        Om_ss = np.linalg.norm(Oms[-200:], axis=1).mean()
        sim_Om.append(Om_ss)
        sim_v.append(f_slip * a * Om_ss)
    sim_Om, sim_v = np.array(sim_Om), np.array(sim_v)
    rr = np.linspace(1.0, 2.0, 200)
    an_Om = np.sqrt(rr ** 2 - 1) / tau

    for r, w, v in zip(ratios, sim_Om, sim_v):
        if r >= 1:
            print(f"E/E_Q={r:4.2f}  Omega={w:7.1f} rad/s  f_rot={w/2/np.pi:5.1f} Hz  v={v*1e6:6.1f} um/s"
                  f"  pi*f*d={w/2*21.6:6.1f} um/s")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(rr, an_Om, "k-", label="analytic  (1/tau) sqrt(E²/E_Q² - 1)")
    ax[0].plot(ratios, sim_Om, "o", color="tab:red", label="simulated steady spin")
    ax[0].axvline(1.0, ls=":", c="gray")
    ax[0].axvspan(1.7, 2.0, color="tab:orange", alpha=0.15, label="paper: twitching above ~1.7")
    ax[0].set_xlabel("E / E_Q"); ax[0].set_ylabel("spin rate Omega [rad/s]")
    ax[0].set_title("Quincke threshold and spin rate"); ax[0].legend(fontsize=8)
    ax[1].plot(ratios, sim_v * 1e6, "o-", color="tab:blue")
    ax[1].plot(q.E_FIG1C / E_Q_measured, q.V_FIG1C * 1e6, "k^", ms=8, label="paper Fig. 1C peaks")
    ax[1].axvspan(1.0, 1.7, color="tab:green", alpha=0.12, label="paper: speed rises with E")
    ax[1].axvspan(1.7, 2.0, color="tab:orange", alpha=0.15, label="paper: twitching")
    ax[1].set_xlabel("E / E_Q"); ax[1].set_ylabel("rolling speed [um/s]")
    ax[1].set_title("Rolling speed (one slip factor, fitted)"); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "stage1_threshold_and_speed.png"), dpi=150)

    # 2) start-up transient and a 2D trajectory at E/E_Q = 1.4
    E = 1.4 * E_Q_measured
    ts, Oms, xs = simulate(E, t_end=0.25, brownian=True, rng=np.random.default_rng(3))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ts * 1e3, np.linalg.norm(Oms, axis=1), "tab:red")
    ax[0].axhline(np.sqrt(1.4 ** 2 - 1) / tau, ls="--", c="k", label="analytic steady value")
    ax[0].set_xlabel("time [ms]"); ax[0].set_ylabel("|Omega| [rad/s]")
    ax[0].set_title("Spontaneous spin-up from rest, E/E_Q = 1.4"); ax[0].legend(fontsize=8)
    for seed, col in zip(range(6), plt.cm.viridis(np.linspace(0, 1, 6))):
        _, _, xs2 = simulate(E, t_end=0.25, brownian=True, rng=np.random.default_rng(seed + 10))
        ax[1].plot(xs2[:, 0] * 1e6, xs2[:, 1] * 1e6, color=col)
        ax[1].plot(0, 0, "ko", ms=3)
    ax[1].set_aspect("equal"); ax[1].set_xlabel("x [um]"); ax[1].set_ylabel("y [um]")
    ax[1].set_title("6 rollers from the same spot: random direction, straight runs")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "stage1_spinup_and_paths.png"), dpi=150)
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
