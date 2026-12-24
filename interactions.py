"""
interactions.py : forces between rollers, for stage 4.

We use the reduced roller model from stage 3 (position x, y and spin-axis angle
psi, constant rolling speed) and add three pair forces:

  1. Contact: a stiff spring that stops spheres overlapping.
  2. Magnetic: each sphere is a point magnetic dipole m = m(B) b along the local
     field (superparamagnetic, so the moment follows the field). Dipoles lined
     up head to tail attract, side by side repel. This is what makes chains.
  3. Electric: each spinning roller carries the tilted Quincke dipole P from
     stage 1: a vertical part P_z and an in-plane part pointing backward along
     its direction of travel. The bottom electrode is a conductor, so each
     dipole also has a mirror image below the electrode. Neighbours in a chain
     sit side by side in P, so this force pushes chains apart, and it grows
     with the drive field. The paper says exactly this competition sets
     whether rollers chain or roll freely.

Optional 4th ingredient, an assumption we test rather than derive:
  4. Alignment: neighbours tend to roll the same way. In ordinary Quincke
     rollers this comes from hydrodynamic and electrostatic interactions
     (Bricard et al., Nature 2013, flocking of Quincke rollers). Here it is
     a simple rate A per neighbour, d(psi_i)/dt += A sum_j sin(psi_j - psi_i).

All positions are (N, 3) arrays with z = 0 for the particle centres (one
radius above the electrode, but only differences matter except for images).
"""
import numpy as np
from scipy.spatial import cKDTree
import quincke_core as q

MU0_4PI = 1e-7                     # mu_0 / (4 pi) [T m / A]
K_E = 1.0 / (4 * np.pi * q.eps_m)  # 1 / (4 pi eps_m) in the oil


def dipole_force(r_vec, p_i, p_j, pref):
    """Force on dipole i from dipole j, with r_vec = r_i - r_j (all (..., 3) arrays).

    F = 3 pref / r^4 [ (p_i.r) p_j + (p_j.r) p_i + (p_i.p_j) r - 5 (p_i.r)(p_j.r) r ]
    with r the unit vector. pref is mu0/4pi for magnets, 1/(4 pi eps) for charges.
    """
    r = np.linalg.norm(r_vec, axis=-1, keepdims=True)
    rh = r_vec / r
    pi_r = np.sum(p_i * rh, axis=-1, keepdims=True)
    pj_r = np.sum(p_j * rh, axis=-1, keepdims=True)
    pij = np.sum(p_i * p_j, axis=-1, keepdims=True)
    # Solid spheres cannot get closer than 2a, so the strength stops growing there.
    # Without this cap, small numerical overlaps run away and piles collapse.
    return 3 * pref / np.maximum(r, 2 * q.a) ** 4 * (pi_r * p_j + pj_r * p_i + pij * rh - 5 * pi_r * pj_r * rh)


def twitch_share(E):
    """Share of time a roller spends oscillating: 0 up to 0.93 V/um, 0.35 at 1.01, then 1.

    0.35 comes from splitting the 1.01 V/um speed histogram (Fig. 1C) into a slow and a
    fast part (0.3 to 0.4 fit well). The straight line through it to 1 is assumed.
    """
    return float(np.clip(0.35 * (E / 1e6 - 0.93) / 0.08, 0.0, 1.0))


class Twitch:
    """Back-and-forth "twitching" at strong drive (the paper's ref. 33).

    Zhang et al., PRL 126, 258001 (2021) measured regular oscillations, not random
    flips, at omega = 0.09 (E/E_c) / tau, with E_c the threshold far from walls. Each
    roller is either rolling (s = +1 or -1) or oscillating (s = cos(omega t + phase)), and
    s multiplies its spin. Near the onset rollers switch between the two; on leaving an
    oscillation the direction is random. t_switch (mean time per oscillating spell) is
    not known from either paper.
    """
    def __init__(self, n, E, dt, rng, share=None, t_switch=0.5):
        self.w = twitch_share(E) if share is None else share
        self.dt, self.rng = dt, rng
        # 5% spread between rollers (assumed), so neighbours do not stay in step
        self.omega = 0.09 * E / q.E_Q_bulk / q.tau * (1 + 0.05 * rng.standard_normal(n))
        self.phase = rng.uniform(0, 2 * np.pi, n)
        self.sign = np.ones(n)
        self.osc = rng.random(n) < self.w
        self.p_out = dt / t_switch if self.w < 1 else 0.0
        self.p_in = self.p_out * self.w / (1 - self.w) if self.w < 1 else 0.0

    def step(self, pos=None, psi=None, drive=True):
        if not drive:
            return None
        u = self.rng.random(len(self.phase))
        out, into = self.osc & (u < self.p_out), ~self.osc & (u < self.p_in)
        self.sign[out] = self.rng.choice([-1.0, 1.0], out.sum())
        self.phase[into] = np.where(self.sign[into] > 0, 0.0, np.pi)   # start without a jump
        self.osc = (self.osc & ~out) | into
        self.phase += self.omega * self.dt
        return np.where(self.osc, np.cos(self.phase), self.sign)


class Interactions:
    def __init__(self, E, k_contact, box=None, r_cut=8 * q.a, align=0.0, r_align=3 * q.a,
                 electric=True, magnetic=True, moment_fn=None,
                 inplane=1.0, k_spin=0.0):
        self.E = E
        self.k_contact = k_contact          # spring constant [N/m]
        self.box = box                      # (Lx, Ly) for periodic edges, or None
        self.r_cut = r_cut                  # ignore dipole forces beyond this
        self.align = align
        self.r_align = r_align
        self.electric, self.magnetic = electric, magnetic
        # moment_fn(pos) -> (N,3) magnetic moments. Default: m(B) along the in-plane
        # field. Give one for a field that is mostly vertical (moments point up).
        self.moment_fn = moment_fn
        # Quincke dipole of a steadily spinning roller (stage 1 algebra)
        Om0 = np.sqrt(max((E / q.E_Q_measured) ** 2 - 1, 0.0)) / q.tau
        self.P_z = E * (q.chi_inf + (q.chi_0 - q.chi_inf) / (1 + (Om0 * q.tau) ** 2))
        # inplane < 1 weakens the in-plane part of P as seen by neighbours (screening).
        self.P_xy = inplane * q.zeta_xy * Om0 / E
        # Extra repulsion between spinning rollers, F = k_spin Omega^2 (2a/r)^4. Not
        # derived: it stands in for the flow-driven repulsion the paper mentions.
        self.F_spin = k_spin * Om0 ** 2                 # [N] at contact
        self.Om0 = Om0
        self.s = None        # spin of each roller / steady spin; set by run() with twitching

    def separations(self, pos):
        d = pos[:, None, :] - pos[None, :, :]          # d[i, j] = r_i - r_j
        if self.box is not None:
            for k, L in enumerate(self.box):
                if L is not None:
                    d[..., k] -= L * np.round(d[..., k] / L)
        return d

    def quincke_dipoles(self, psi):
        """P for each roller: backward along travel, plus the vertical part."""
        n = len(psi)
        P = np.zeros((n, 3))
        P[:, 0], P[:, 1] = -self.P_xy * np.sin(psi), self.P_xy * np.cos(psi)
        P[:, 2] = self.P_z
        if self.s is not None:      # the dipole follows the momentary spin (quasi-steady)
            P[:, :2] *= self.s[:, None]
            P[:, 2] = self.E * (q.chi_inf + (q.chi_0 - q.chi_inf) / (1 + (self.s * self.Om0 * q.tau) ** 2))
        return P

    def pairs(self, pos, r_max):
        """Neighbours closer than r_max: indices i < j, and r_i - r_j. Uses a KD-tree."""
        i, j = cKDTree(pos[:, :2]).query_pairs(r_max, output_type="ndarray").T \
            if self.box is None else self._pairs_periodic(pos, r_max)
        d = pos[i] - pos[j]
        if self.box is not None:
            for k, L in enumerate(self.box):
                if L is not None:
                    d[:, k] -= L * np.round(d[:, k] / L)
        return i, j, d

    def _pairs_periodic(self, pos, r_max):
        # cKDTree wants every axis periodic, so give a non-periodic axis a huge period
        xy, size = pos[:, :2].copy(), []
        for k, L in enumerate(self.box):
            if L is None:
                xy[:, k] += 0.5; size.append(1.0)
            else:
                xy[:, k] %= L
                xy[xy[:, k] >= L, k] = 0.0
                size.append(L)
        return cKDTree(xy, boxsize=size).query_pairs(r_max, output_type="ndarray").T

    def forces(self, pos, psi, B):
        n = len(pos)
        i, j, rv = self.pairs(pos, self.r_cut)
        F = np.zeros((n, 3))
        if len(i) == 0:
            return F
        r = np.linalg.norm(rv, axis=1, keepdims=True)
        # 1) contact spring for overlapping spheres (equal and opposite)
        f = self.k_contact * np.clip(2 * q.a - r, 0, None) * rv / r
        # 2) magnetic dipoles along the local field (equal and opposite)
        if self.magnetic:
            if self.moment_fn is not None:
                m = self.moment_fn(pos)
            else:
                Bmag = np.linalg.norm(B, axis=1, keepdims=True)
                m = q.m_of_B(Bmag) * np.divide(B, Bmag, out=np.zeros_like(B), where=Bmag > 0)
            f = f + dipole_force(rv, m[i], m[j], MU0_4PI)
        # 2b) spin-driven repulsion (phenomenological, off by default)
        if self.F_spin and self.electric:                # electric is False when the drive is off
            w = 1.0 if self.s is None else 0.5 * (self.s[i] ** 2 + self.s[j] ** 2)[:, None]
            f = f + w * self.F_spin * (2 * q.a / np.maximum(r, 2 * q.a)) ** 4 * rv / r
        fi, fj = f, -f
        # 3) electric Quincke dipoles, with the mirror image of the other in the electrode
        if self.electric:
            P = self.quincke_dipoles(psi)
            Pimg = P * np.array([-1.0, -1.0, 1.0])       # image of a dipole in a conductor
            up = np.array([0.0, 0.0, 2 * q.a])           # image sits 2a below the centre
            direct = dipole_force(rv, P[i], P[j], K_E)
            fi = fi + direct + dipole_force(rv + up, P[i], Pimg[j], K_E)
            fj = fj - direct + dipole_force(-rv + up, P[j], Pimg[i], K_E)
        for k in (0, 1):
            F[:, k] = np.bincount(i, fi[:, k], n) + np.bincount(j, fj[:, k], n)
        return F

    def alignment(self, pos, psi):
        """d(psi)/dt from the optional alignment rule."""
        n = len(psi)
        if self.align == 0.0:
            return np.zeros(n)
        i, j, _ = self.pairs(pos, self.r_align)
        s = np.sin(psi[j] - psi[i])
        return self.align * (np.bincount(i, s, n) - np.bincount(j, s, n))


def run(pos, psi, t_end, dt, E, field, ext_force, inter, record_every=100, walls_x=None,
        on=None, twitch=None):
    """Integrate many interacting rollers with the reduced model.

    field(pos, t) -> (N,3) in-plane B,  ext_force(pos, t) -> (N,3) external force,
    walls_x = (xmin, xmax) for hard side walls (soft spring), on(t) -> True if the
    electric drive is on (rollers stop rolling when it is off). twitch: a Twitch, a Crowd
    (crowd_model.py), or None.
    """
    V0 = q.steady_speed(E)
    ts, xs, ps = [0.0], [pos.copy()], [psi.copy()]
    t = 0.0
    for step in range(int(round(t_end / dt))):
        drive = True if on is None else on(t)
        B = field(pos, t)
        Bmag = np.linalg.norm(B, axis=1)
        phi = np.arctan2(B[:, 1], B[:, 0])
        # alignment (explicit), then exact relaxation of the spin axis to the field
        if drive:
            psi = psi + dt * inter.alignment(pos, psi)
        Gamma = q.alpha_aniso * q.m_of_B(Bmag) * Bmag / q.zeta_z
        dd = (psi - phi + np.pi / 2) % np.pi - np.pi / 2
        psi = phi + np.arctan(np.tan(dd) * np.exp(-Gamma * dt)) + (psi - phi - dd)
        vel = np.zeros_like(pos)
        if drive:
            vel[:, 0], vel[:, 1] = V0 * np.sin(psi), -V0 * np.cos(psi)
            if twitch is not None:
                inter.s = twitch.step(pos, psi)
                vel *= inter.s[:, None]
            F = inter.forces(pos, psi, B)
        else:
            if twitch is not None:
                twitch.step(pos, psi, False)
            E_save, inter.E = inter.E, 0.0
            el, inter.electric = inter.electric, False
            F = inter.forces(pos, psi, B)
            inter.E, inter.electric = E_save, el
        F += ext_force(pos, t)
        if walls_x is not None:
            lo, hi = walls_x
            F[:, 0] += inter.k_contact * (np.clip(lo + q.a - pos[:, 0], 0, None)
                                          - np.clip(pos[:, 0] - (hi - q.a), 0, None))
        vel += F / q.gamma_t
        pos = pos + vel * dt
        if inter.box is not None:
            for k, L in enumerate(inter.box):
                if L is not None:
                    pos[:, k] %= L
        t += dt
        if (step + 1) % record_every == 0:
            ts.append(t); xs.append(pos.copy()); ps.append(psi.copy())
    return np.array(ts), np.array(xs), np.array(ps)


def clusters(pos, box=None, contact=2.3 * q.a):
    """Label touching groups (simple union-find). Returns an array of cluster sizes per particle."""
    n = len(pos)
    d = pos[:, None, :2] - pos[None, :, :2]
    if box is not None:
        for k, L in enumerate(box):
            if L is not None:
                d[..., k] -= L * np.round(d[..., k] / L)
    adj = np.linalg.norm(d, axis=-1) < contact
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i, j in zip(*np.nonzero(np.triu(adj, 1))):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj
    roots = np.array([find(i) for i in range(n)])
    _, inv, counts = np.unique(roots, return_inverse=True, return_counts=True)
    return counts[inv]
