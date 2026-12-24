"""
crowd_model.py : every bead of a crowd carries its own surface charge (stage 8).

Joins electrode_model.py (one bead that can roll or twitch, stage 7) to interactions.py
(forces between beads). No rule says which bead twitches: that follows from its charge.

New ingredient: a spinning bead stirs the oil, and the stirred oil turns its neighbours.
The flow is that of a point torque above a no-slip wall (Blake & Chwang 1974). A neighbour
turns at half the local vorticity. `coupling` multiplies this estimate (1 = as derived;
0 = beads do not turn each other). Point torques are only rough for touching beads, and the
top electrode is ignored for the flow, so `coupling` should be scanned. (Corrected in stage 9: the
wall drag makes the true one-wall estimate 1.45, and the top electrode matters. See crowd2.py.)

Left out: neighbours' flow carrying a bead along, and neighbours' electric field changing how
a bead charges. Each bead spins about its own axis (angle psi, held by the magnetic field).
"""
import numpy as np
from scipy.sparse import csr_matrix
import quincke_core as q
import stage7_twitch_cause as s7


def rotlet_flow(x, L, h):
    """Velocity at x (..., 3) for a torque 8 pi mu L (L in-plane) at (0, 0, h), no slip at z = 0."""
    e = np.zeros((3, 3, 3))
    e[0, 1, 2] = e[1, 2, 0] = e[2, 0, 1] = 1; e[0, 2, 1] = e[2, 1, 0] = e[1, 0, 2] = -1
    r, R = x - np.array([0, 0, h]), x + np.array([0, 0, h])
    r1, R1 = (np.linalg.norm(v, axis=-1, keepdims=True) for v in (r, R))
    w = np.einsum("kj,j->k", e[:, :, 2], L)                       # e_kj3 L_j
    wR = (R @ w)[..., None]
    return (np.cross(L, r) / r1 ** 3 - np.cross(L, R) / R1 ** 3
            + 2 * h * (w / R1 ** 3 - 3 * R * wR / R1 ** 5) + 6 * R * wR * R[..., 2:] / R1 ** 5)


def turning_table(h, rmax, n=400):
    """Spin given to a neighbour per unit spin of the source, when the axis of both points
    along the line between them (first column) or across it (second). Lengths in a."""
    d = np.linspace(2.0, rmax, n)
    out, eps = [], 1e-4
    for axis in (0, 1):
        L, x = np.eye(3)[axis], np.stack([d, 0 * d, 0 * d + h], 1)
        du = np.stack([(rotlet_flow(x + eps * k, L, h) - rotlet_flow(x - eps * k, L, h)) / (2 * eps)
                       for k in np.eye(3)], 1)                    # du[:, i, j] = d_i u_j
        curl = [du[:, 1, 2] - du[:, 2, 1], du[:, 2, 0] - du[:, 0, 2]][axis]
        out.append(0.5 * curl)
    return d, np.array(out)


class Crowd:
    """Use as the `twitch` argument of interactions.run: step() returns spin / steady rolling spin."""
    def __init__(self, n, E, dt, rng, coupling=1.0, profile="linear2", lmax=5, substeps=2, gap=0.1,
                 r_cut=8.0, noise=1e-3, every=1):
        self.r = r = s7.bead(profile, E, gap=gap, lmax=lmax)
        self.E, self.h, self.sub, self.c, self.rng = E / s7.E_U, dt / s7.T_U / substeps, substeps, coupling, rng
        self.r_cut, self.noise = r_cut, noise
        self.every, self.count, self.G = every, 0, None      # neighbours move little: refresh G every few steps
        self.d, self.tab = turning_table(1 + gap, r_cut)
        y = None                                                   # steady rolling, reached gently
        for e in np.linspace(0.5, E / 1e6, 5):
            y = r.run(e * 1e6 / s7.E_U, 60, y, n_out=50)[3]
        self.roll_state = y[:-1] * 1.0
        self.roll = r.omega(self.roll_state, self.E)
        self.rest = np.linalg.lstsq(r.J_q, -r.J_E * self.E, rcond=None)[0]
        self.size = np.linalg.norm(self.rest)
        self.q = np.zeros((n, r.n))                                # drive just switched on
        self.s = np.zeros(n)

    def turn_matrix(self, pos, psi):
        from scipy.spatial import cKDTree
        n, x = len(pos), pos[:, :2] / q.a
        i, j = cKDTree(x).query_pairs(self.r_cut, output_type="ndarray").T
        d = x[i] - x[j]; r = np.linalg.norm(d, axis=1); d /= r[:, None]
        ax = np.stack([np.cos(psi), np.sin(psi)], 1)
        ci, cj = np.sum(ax[i] * d, 1), np.sum(ax[j] * d, 1)
        along, across = (np.interp(r, self.d, t) for t in self.tab)
        g = along * ci * cj + across * (np.sum(ax[i] * ax[j], 1) - ci * cj)
        return csr_matrix((np.r_[g, g], (np.r_[i, j], np.r_[j, i])), shape=(n, n)) * self.c

    def rate(self, Q, E, G):
        r = self.r
        N, P = Q @ r.N_q.T + r.N_E * E, Q @ r.P_q.T + r.P_E * E
        DQ = Q @ r.D.T
        own = -np.sum(N * (P @ r.D.T), 1) / (8 * np.pi * r.fr)
        Om = own + (G @ own if G is not None else 0.0)             # torque-driven, so no feedback loop
        return -Om[:, None] * DQ - Q @ r.J_q.T - r.J_E * E, Om

    def step(self, pos, psi, drive=True):
        """Advance all charges by one time step (4th order Runge-Kutta). Returns the mean spin."""
        E, h = self.E if drive else 0.0, self.h
        if not drive and np.abs(self.q).max() < 1e-9 * self.size:   # drive off: charge has leaked away
            self.q[:] = 0.0; self.s = np.zeros(len(self.q)); self.count = 0
            return self.s
        if self.c and drive and self.count % self.every == 0:
            self.G = self.turn_matrix(pos, psi)
        self.count = self.count + 1 if drive else 0
        G = self.G if self.c and drive else None
        tot = 0.0
        for _ in range(self.sub):
            k1, o1 = self.rate(self.q, E, G)
            k2, o2 = self.rate(self.q + h / 2 * k1, E, G)
            k3, o3 = self.rate(self.q + h / 2 * k2, E, G)
            k4, o4 = self.rate(self.q + h * k3, E, G)
            self.q = self.q + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            tot = tot + (o1 + 2 * o2 + 2 * o3 + o4) / 6
        # tiny random charge: lets a bead leave exact rest, as any real bead would
        if drive:
            self.q += self.noise * self.size * np.sqrt(self.h * self.sub) * self.rng.standard_normal(self.q.shape)
        self.s = tot / self.sub / self.roll
        return self.s
