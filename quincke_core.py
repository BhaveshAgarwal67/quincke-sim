"""
quincke_core.py : shared physics for the magnetic Quincke roller simulator.

Paper being modelled:
  Reyes Garza et al., "Magnetic Quincke rollers with tunable single-particle
  dynamics and collective states", Sci. Adv. 2023, doi 10.1126/sciadv.adh2522.

Everything is SI units (metres, seconds, volts, tesla). Each roller is described by
  P   : the induced electric dipole (3-vector).   This is what makes it spin (Quincke).
  n   : a unit vector fixed in the particle body, its magnetic "easy axis".
  pos : its position on the bottom electrode (we only use x and y).
All functions work on arrays of shape (N, 3), so N independent rollers are
simulated at once (NumPy does the loop over particles for us, which is fast).

See NOTES.md in this folder for the physics behind every line.
"""
import numpy as np

EPS0 = 8.854e-12          # vacuum permittivity [F/m]
KT = 4.11e-21             # thermal energy at room temperature [J]
Z_HAT = np.array([0.0, 0.0, 1.0])

# ---------------------------------------------------------------- parameters
# (paper)  = value taken from the paper
# (assumed)= typical literature value, the paper does not give it
# (fitted) = chosen so the model reproduces a number the paper measured
a = 21.6e-6 / 2            # particle radius [m]                       (paper)
sigma_m = 1e-8             # liquid conductivity [S/m]                  (paper)
E_Q_measured = 0.6e6       # Quincke threshold field [V/m]              (paper)
mu = 1.34e-3               # n-dodecane viscosity [Pa s]                (assumed)
eps_m = 2.0 * EPS0         # liquid permittivity                        (assumed)
S = 3.9 / 2.0              # particle/liquid permittivity ratio, silica (assumed)
R = 0.0                    # particle/liquid conductivity ratio         (assumed)
# Most common rolling speeds read off the histogram peaks in the paper's Fig. 1C
# (by eye, about +-3 um/s). 1.01 V/um is left out: its histogram is broad with no
# single peak, because twitching starts there.                      (paper, read off)
E_FIG1C = np.array([0.67, 0.76, 0.84, 0.93]) * 1e6     # [V/m]
V_FIG1C = np.array([25.0, 35.0, 53.0, 101.0]) * 1e-6   # [m/s]

# Magnetic properties, Frohlich-Kennelly fit from the paper:
#   m(B) = m_s * k B / (m_s + k B)
m_s = 4.5e-11              # saturation moment [A m^2]                  (paper)
k_FK = 2.4e-9              # initial slope [A m^2 / T]                  (paper)
# Strength of the built-in magnetic anisotropy, as a fraction of m*B.
# The paper only says it is "weak". Stage 2 scans it: about 0.05 or more is
# needed for the spin axis to lock to an 11 mT field as the paper sees, so
# we use 0.1, which locks at every field from E/E_Q = 1.2 to 1.7.    (assumed)
alpha_aniso = 0.1

# ---------------------------------------------------------------- derived
# Maxwell-Wagner charge relaxation time: how fast surface charge rearranges.
tau = (eps_m / sigma_m) * (S + 2) / (R + 2)
# Quincke threshold for a sphere far from any wall (Jones / Pradillo et al.).
E_Q_bulk = np.sqrt(2 * sigma_m * mu * (R + 2) ** 2 / (3 * eps_m ** 2 * (S - R)))
# Near the electrode the spin is harder (extra drag). We lump that into one
# factor kappa so that the model threshold equals the measured 0.6 V/um. (fitted)
kappa = (E_Q_measured / E_Q_bulk) ** 2
zeta_xy = kappa * 8 * np.pi * mu * a ** 3       # drag for spin about an in-plane axis
# Spin about the vertical axis near a wall: drag factor zeta(3) = 1.202 for a
# sphere touching a plane (Goldman, Cox & Brenner 1967 limit).        (assumed)
zeta_z = 1.202 * 8 * np.pi * mu * a ** 3
ZETA = np.array([zeta_xy, zeta_xy, zeta_z])     # rotational drag, per axis

# Clausius-Mossotti factors and polarizabilities: high-frequency (inf) and
# steady (0) response of the sphere to a field.
K_inf, K_0 = (S - 1) / (S + 2), (R - 1) / (R + 2)
chi_inf = 4 * np.pi * eps_m * a ** 3 * K_inf
chi_0 = 4 * np.pi * eps_m * a ** 3 * K_0

# Rolling: a sphere spinning at Omega next to a wall moves at v = f * a * Omega,
# with f < 1 because it slips. One constant f, least-squares fit to Fig. 1C. (fitted)
# (Until 23 Dec 2026 this came from an assumed 10 nm gap, f = 0.145, which made
# rollers 5 to 9 times too fast. The paper says they mostly hover.)
_surface = a * np.sqrt((E_FIG1C / E_Q_measured) ** 2 - 1) / tau    # a * Omega [m/s]
f_slip = np.sum(V_FIG1C * _surface) / np.sum(_surface ** 2)
# Translational drag, as a multiple of free Stokes drag. Such a small f means a
# hovering sphere, not a 10 nm gap. Far-field (Faxen) wall formulas for a sphere
# hovering 0.5 to 2 um above the electrode in a 30 um cell, adding both walls,
# give about 2.7 to 3.3. The old 10 nm gap gave 4.7.                 (assumed)
drag_factor = 3.0
gamma_t = drag_factor * 6 * np.pi * mu * a


def m_of_B(Bmag):
    """Induced magnetic moment [A m^2] for field magnitude Bmag [T] (Frohlich-Kennelly)."""
    return m_s * k_FK * Bmag / (m_s + k_FK * Bmag)


def steady_speed(E):
    """Analytic steady rolling speed [m/s] at field E [V/m] (zero below threshold)."""
    r2 = (E / E_Q_measured) ** 2
    return f_slip * a * np.sqrt(np.maximum(r2 - 1.0, 0.0)) / tau


def rates(P, n, E, B, alpha=None):
    """Time derivatives for N rollers.

    P, n : (N, 3) arrays.   E : field magnitude [V/m], pointing along +z.
    B    : (N, 3) in-plane magnetic field at each roller [T].
    Returns dP/dt, dn/dt and the angular velocity Omega, all (N, 3).
    """
    alpha = alpha_aniso if alpha is None else alpha
    Evec = E * Z_HAT
    # 1) Electric (Quincke) torque: the tilted dipole P feels a torque P x E.
    T = np.cross(P, Evec)
    # 2) Magnetic anisotropy torque. Energy U = -(1/2) alpha m(B) B (n.b)^2,
    #    so the torque is alpha m(B) B (n.b) (n x b). It is zero when the easy
    #    axis n is parallel (or antiparallel) to the field direction b.
    Bmag = np.linalg.norm(B, axis=1, keepdims=True)
    b = np.divide(B, Bmag, out=np.zeros_like(B), where=Bmag > 0)
    K = alpha * m_of_B(Bmag) * Bmag
    T = T + K * np.sum(n * b, axis=1, keepdims=True) * np.cross(n, b)
    # 3) No inertia at this size (Reynolds number ~ 1e-4), so torque balances
    #    drag instantly: Omega = T / zeta, axis by axis.
    Om = T / ZETA
    # 4) Charge relaxation (Maxwell-Wagner) plus advection of the charge by the
    #    spinning surface. This feedback is what makes the rest state unstable.
    dP = np.cross(Om, P - chi_inf * Evec) - (P - chi_0 * Evec) / tau
    # 5) The easy axis is glued to the body, so it turns with the body.
    dn = np.cross(Om, n)
    return dP, dn, Om


def velocity(Om, F):
    """Velocity on the electrode: rolling from the spin plus drift from a force F."""
    v = f_slip * a * np.cross(Om, Z_HAT) + F / gamma_t
    v[:, 2] = 0.0
    return v


def rk4_step(P, n, pos, t, dt, E, field, force, alpha=None):
    """One Runge-Kutta 4 step. field(pos, t) and force(pos, t) return (N, 3) arrays."""
    def f(P_, n_, pos_, t_):
        dP, dn, Om = rates(P_, n_, E, field(pos_, t_), alpha)
        return dP, dn, velocity(Om, force(pos_, t_)), Om
    k1 = f(P, n, pos, t)
    k2 = f(P + 0.5 * dt * k1[0], n + 0.5 * dt * k1[1], pos + 0.5 * dt * k1[2], t + 0.5 * dt)
    k3 = f(P + 0.5 * dt * k2[0], n + 0.5 * dt * k2[1], pos + 0.5 * dt * k2[2], t + 0.5 * dt)
    k4 = f(P + dt * k3[0], n + dt * k3[1], pos + dt * k3[2], t + dt)
    P = P + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
    n = n + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
    n /= np.linalg.norm(n, axis=1, keepdims=True)      # keep it a unit vector
    pos = pos + dt / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
    return P, n, pos, k4[3]


def initial_state(N, E, rng, n_mode="random"):
    """Rollers at rest: P at its static value plus a tiny random tilt.

    n_mode = "random"  : easy axes point anywhere (as after mixing the sample)
           = "x"       : easy axes along +x (as if pre-aligned by a field along x)
    """
    P = np.tile(chi_0 * E * Z_HAT, (N, 1)) + 1e-3 * abs(chi_0 * E) * rng.standard_normal((N, 3))
    if n_mode == "random":
        n = rng.standard_normal((N, 3))
    else:
        n = np.tile([1.0, 0.0, 0.0], (N, 1)) + 0.05 * rng.standard_normal((N, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return P, n, np.zeros((N, 3))


def summary():
    lines = [
        f"tau = {tau*1e3:.2f} ms,  E_Q bulk = {E_Q_bulk/1e6:.3f} V/um,  wall factor kappa = {kappa:.2f}",
        f"slip f = {f_slip:.3f},  translational drag gamma_t = {gamma_t:.3e} N s/m",
        f"m(11 mT) = {m_of_B(0.011):.2e} A m^2,  m(190 mT) = {m_of_B(0.19):.2e} A m^2"
        f" ({m_of_B(0.19)/m_s*100:.0f}% of saturation)",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(summary())
