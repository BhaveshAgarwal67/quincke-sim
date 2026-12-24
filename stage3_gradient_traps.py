"""
Stage 3: magnetic field gradients. A constant force, and a quadratic trap.

What the paper reports (Reyes Garza et al., Sci. Adv. 2023):
  * a big permanent magnet gives a field falling from 190 mT to 160 mT over
    1200 um (25 T/m), which pulls each particle with about 1.0 nN
    (2.2 nN at 50 T/m), and the particles are 90 to 95% saturated there;
  * this builds steady density gradients "analogous to sedimentation";
  * an axisymmetric magnet gives a quadratic trap, where a dense crowd of
    rollers forms a rotating vortex.

Two ideas in this stage:
  1. Force = m(B) * gradient, with m(B) from the paper's Frohlich-Kennelly fit.
     We check it against the paper's 1.0 nN.
  2. A reduced model. In strong fields the full model (quincke_core) becomes
     stiff: the easy axis snaps to the field in well under a millisecond, while
     the interesting motion takes minutes. So once a roller is spinning steadily
     we keep only what matters on long times:
        position x, y   and   the in-plane angle psi of its spin axis.
     Speed is the steady value v(E) from stage 1. The spin axis is pulled
     toward the field direction phi by the same anisotropy torque as stage 2:
        d(psi)/dt = -Gamma sin(psi - phi) cos(psi - phi),  Gamma = alpha m(B) B / zeta_z
     which has the exact solution tan(psi - phi)(t) = tan(psi - phi)(0) exp(-Gamma t),
     so we can take large time steps without blowing up. Part 2 checks the reduced
     model against the full model before we trust it.

Run:  python3 stage3_gradient_traps.py      (writes stage3_*.png here, ~2 minutes)
"""
import os
import numpy as np
import quincke_core as q

OUT = os.path.dirname(os.path.abspath(__file__))
R_FIELD = 1.4
E = R_FIELD * q.E_Q_measured
V0 = q.steady_speed(E)

# ---- quadratic trap (assumed geometry; the paper gives no numbers for it)
# Force F = -k_trap * r, sized so it is 1 nN at r = 600 um (the paper's force scale).
K_TRAP = 1.0e-9 / 600e-6
# In-plane field points outward from the axis and grows linearly: B = G_R * r.
# 20 mT at 600 um, i.e. 33 T/m. Above the magnet's axis the field is mostly
# vertical; we ignore that vertical part here (see NOTES.md).
G_R = 0.020 / 600e-6


def trap_field(pos, t=0.0):
    B = G_R * pos.copy(); B[:, 2] = 0.0
    return B


def trap_force(pos, t=0.0):
    F = -K_TRAP * pos.copy(); F[:, 2] = 0.0
    return F


def reduced_run(pos, psi, t_end, dt, field, force, record_every=100, walls=None):
    """Reduced roller model: positions (N,3), spin axis angles psi (N,)."""
    ts, xs, ps = [], [], []
    t = 0.0
    for i in range(int(round(t_end / dt))):
        B = field(pos, t)
        Bmag = np.linalg.norm(B, axis=1)
        phi = np.arctan2(B[:, 1], B[:, 0])
        Gamma = q.alpha_aniso * q.m_of_B(Bmag) * Bmag / q.zeta_z
        # exact relaxation of the spin axis toward the field line (mod 180 deg)
        d = (psi - phi + np.pi / 2) % np.pi - np.pi / 2
        psi = phi + np.arctan(np.tan(d) * np.exp(-Gamma * dt)) + (psi - phi - d)
        # rolling direction is 90 deg clockwise of the spin axis (v ~ Omega x z)
        vel = V0 * np.stack([np.sin(psi), -np.cos(psi), np.zeros_like(psi)], axis=1)
        vel += force(pos, t) / q.gamma_t
        pos = pos + vel * dt
        if walls is not None:
            pos[:, 0] = np.clip(pos[:, 0], walls[0], walls[1])
        t += dt
        if i % record_every == 0:
            ts.append(t); xs.append(pos.copy()); ps.append(psi.copy())
    return np.array(ts), np.array(xs), np.array(ps)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    print(q.summary())

    # ---------- Part 1: force from the Frohlich-Kennelly moment vs the paper
    for B, G, paper in [(0.19, 25.0, 1.0)]:
        F = q.m_of_B(B) * G
        print(f"B={B*1e3:.0f} mT, gradient {G:.0f} T/m: model force {F*1e9:.2f} nN (paper about {paper} nN)")
        print(f"   drift speed F/gamma_t = {F/q.gamma_t*1e6:.0f} um/s, rolling speed {V0*1e6:.0f} um/s")
    m_needed = 2.2e-9 / 50.0
    print(f"2.2 nN at 50 T/m needs m = {m_needed:.2e} A m^2 = {m_needed/q.m_s*100:.0f}% of saturation")

    # ---------- Part 2: reduced model vs full model in the trap (short run)
    rng = np.random.default_rng(11)
    N = 6
    start = np.zeros((N, 3))
    ang0 = rng.uniform(0, 2 * np.pi, N)
    start[:, 0], start[:, 1] = 200e-6 * np.cos(ang0), 200e-6 * np.sin(ang0)
    # full model: begin already rolling, spin axis along the local field line
    phi0 = np.arctan2(start[:, 1], start[:, 0])
    sgn = rng.choice([-1.0, 1.0], N)            # spin either way along the axis
    Om_mag = np.sqrt(R_FIELD ** 2 - 1) / q.tau
    psi0 = phi0 + (sgn < 0) * np.pi
    # dipole that gives Omega along psi0: Omega = P x E / zeta  ->  P_xy perpendicular
    Pxy = q.zeta_xy * Om_mag / E
    # P x (E z) = E (P_y, -P_x, 0), so P_xy = (zeta Omega / E) (-sin psi, cos psi)
    P = np.stack([-Pxy * np.sin(psi0), Pxy * np.cos(psi0), np.zeros(N)], axis=1)
    # z part of P at the rolling steady state (from stage 1 algebra)
    P[:, 2] = q.chi_inf * E + (q.chi_0 - q.chi_inf) * E / (1 + (Om_mag * q.tau) ** 2)
    n = np.stack([np.cos(phi0), np.sin(phi0), np.zeros(N)], axis=1)
    pos = start.copy()
    dt_full, T_cmp = q.tau / 40, 1.0
    full_xy = [pos[:, :2].copy()]
    t = 0.0
    for i in range(int(T_cmp / dt_full)):
        P, n, pos, Om = q.rk4_step(P, n, pos, t, dt_full, E, trap_field, trap_force)
        t += dt_full
        if i % 40 == 0:
            full_xy.append(pos[:, :2].copy())
    full_xy = np.array(full_xy)
    _, red_xs, _ = reduced_run(start.copy(), psi0.copy(), T_cmp, 1e-3, trap_field, trap_force, record_every=5)
    gap = np.linalg.norm(full_xy[-1] - red_xs[-1, :, :2], axis=1)
    print(f"reduced vs full after {T_cmp:.0f} s: position difference {gap.mean()*1e6:.1f} um "
          f"(path length {V0*T_cmp*1e6:.0f} um)")

    # ---------- Part 3: many independent rollers in the trap, 30 s
    rng = np.random.default_rng(4)
    N = 300
    r0 = 600e-6 * np.sqrt(rng.uniform(0, 1, N))
    th0 = rng.uniform(0, 2 * np.pi, N)
    pos = np.stack([r0 * np.cos(th0), r0 * np.sin(th0), np.zeros(N)], axis=1)
    psi = rng.uniform(0, 2 * np.pi, N)
    T_trap, dt = 30.0, 1e-3
    ts, xs, ps = reduced_run(pos, psi, T_trap, dt, trap_field, trap_force, record_every=10)
    r = np.linalg.norm(xs[..., :2], axis=2)
    # sense of rotation: sign of (x * vy - y * vx)
    vx, vy = np.sin(ps[-1]), -np.cos(ps[-1])
    L = xs[-1, :, 0] * vy - xs[-1, :, 1] * vx
    ccw = np.mean(L > 0)
    # predicted ring radius where outward lag balances inward drift (NOTES.md)
    r_star = (V0 ** 2 * q.zeta_z * q.gamma_t / (q.alpha_aniso * q.k_FK * G_R ** 2 * K_TRAP)) ** 0.25
    print(f"trap: after {T_trap:.0f} s median radius {np.median(r[-1])*1e6:.0f} um "
          f"(10-90%: {np.percentile(r[-1],10)*1e6:.0f}-{np.percentile(r[-1],90)*1e6:.0f}), "
          f"predicted ring {r_star*1e6:.0f} um; counter-clockwise fraction {ccw:.2f}")
    on_ring = np.mean(np.abs(r / r_star - 1) < 0.1, axis=1)
    print(f"   90% of rollers are within 10% of the ring after {ts[np.argmax(on_ring > 0.9)]:.1f} s")

    # ---------- Part 4: constant force (the paper's 25 T/m magnet) in a channel
    rng = np.random.default_rng(8)
    N = 200
    W = 1200e-6
    G_lin = 25.0

    def lin_field(pos, t):  # along +x, falling from 190 mT at x=0 to 160 mT at x=W
        B = np.zeros_like(pos); B[:, 0] = 0.19 - G_lin * pos[:, 0]; return B

    def lin_force(pos, t):  # toward the strong-field side (-x)
        F = np.zeros_like(pos); F[:, 0] = -q.m_of_B(0.19 - G_lin * pos[:, 0]) * G_lin; return F

    pos = np.stack([rng.uniform(0, W, N), rng.uniform(0, 2000e-6, N), np.zeros(N)], axis=1)
    psi = rng.uniform(0, 2 * np.pi, N)
    tl, xl, pl = reduced_run(pos, psi, 2.0, 1e-3, lin_field, lin_force, record_every=50, walls=(0, W))
    # drift speed measured early, on rollers still far from the wall
    far = xl[0, :, 0] > 500e-6
    i3 = np.searchsorted(tl, 0.3)
    drift = ((xl[i3, far, 0] - xl[0, far, 0]) / (tl[i3] - tl[0])).mean()
    pred = -(q.m_of_B(0.19 - G_lin * xl[0, far, 0]) * G_lin / q.gamma_t).mean()
    at_wall = np.mean(xl[-1, :, 0] < 1e-6)
    print(f"channel: drift {drift*1e6:.0f} um/s (force/drag predicts {pred*1e6:.0f}); "
          f"{at_wall*100:.0f}% of rollers at the strong-field wall after {tl[-1]:.0f} s")

    # ---------- figures
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
    for k in range(6):
        ax[0].plot(full_xy[:, k, 0] * 1e6, full_xy[:, k, 1] * 1e6, "k-", lw=2.5, alpha=0.35)
        ax[0].plot(red_xs[:, k, 0] * 1e6, red_xs[:, k, 1] * 1e6, "-", lw=1)
    ax[0].plot([], [], "k-", lw=2.5, alpha=0.35, label="full model")
    ax[0].plot([], [], "C0-", label="reduced model")
    ax[0].set_aspect("equal"); ax[0].legend(fontsize=8)
    ax[0].set_xlabel("x [um]"); ax[0].set_ylabel("y [um]")
    ax[0].set_title("Check: reduced vs full model, 1 s in the trap")

    sel = np.arange(0, 300, 15)
    for k in sel:
        col = "tab:red" if L[k] > 0 else "tab:blue"
        ax[1].plot(xs[:, k, 0] * 1e6, xs[:, k, 1] * 1e6, color=col, lw=0.6)
    circ = np.linspace(0, 2 * np.pi, 200)
    ax[1].plot(r_star * 1e6 * np.cos(circ), r_star * 1e6 * np.sin(circ), "k--", lw=1, label="predicted ring")
    ax[1].plot([], [], color="tab:red", label="counter-clockwise")
    ax[1].plot([], [], color="tab:blue", label="clockwise")
    ax[1].set_aspect("equal"); ax[1].legend(fontsize=8, loc="upper right")
    ax[1].set_xlabel("x [um]"); ax[1].set_ylabel("y [um]")
    ax[1].set_title("Quadratic trap: single rollers settle on a ring")

    ax[2].hist(xl[0, :, 0] * 1e6, bins=24, range=(0, 1200), alpha=0.5, label="start")
    for tt in [0.5, 1.0]:
        j = np.searchsorted(tl, tt)
        ax[2].hist(xl[j, :, 0] * 1e6, bins=24, range=(0, 1200), alpha=0.5, label=f"{tt:.1f} s")
    ax[2].set_xlabel("x [um] (field 190 mT at x = 0, 160 mT at 1200 um)")
    ax[2].set_ylabel("rollers"); ax[2].legend(fontsize=8)
    ax[2].set_title(f"25 T/m gradient: rollers drift at {abs(drift)*1e6:.0f} um/s to the wall")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "stage3_gradient_traps.png"), dpi=150)
    print("figure written to", OUT)


if __name__ == "__main__":
    main()
