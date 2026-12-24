"""
electrode_model.py : one Quincke roller near an electrode, with uneven charging (stage 7).

Follows Zhang et al., PRL 126, 258001 (2021), supplement section 5 (the paper's ref. 33 for
twitching). They used finite elements; here the surface charge q is a sum of spherical
harmonics instead, and the electrode is handled with mirror images.

  1. Given q and the applied field, find the potential inside and outside the sphere
     (it is zero on the electrode).
  2. Charge balance on the surface:   dq/dt = - Omega (d/d alpha) q - s(z) sigma E_n
     The first term is charge carried round by the spin, the second is charging by the oil.
     s(z) <= 1 is the conductivity at height z over its bulk value. Near an electrode the
     oil runs short of ions, so s falls towards it. s = 1 is the ordinary Quincke model.
  3. No inertia: Omega = electric torque / (8 pi mu a^3 fr), fr = extra drag near the wall.

Units inside this file: length a, time eps_m/sigma_m, field sqrt(mu sigma_m)/eps_m.
In these units the far-from-wall threshold is E_c = sqrt(8 / (3 S)).
The roller is assumed to stay in one vertical plane at a fixed height.
"""
import numpy as np
from scipy.special import lpmv, gammaln
from scipy.integrate import solve_ivp


class Roller:
    def __init__(self, S, gap=0.1, fr=1.45, profile=None, height=None, lmax=14, wall=True):
        """S permittivity ratio, gap = distance to electrode / a, profile(z) -> s with z in
        units of a above the electrode, height = cell height / a (adds the top electrode)."""
        self.S, self.fr = S, fr
        self.push = 0.0          # extra spin from outside, e.g. dragged by neighbours' flow
        h = 1.0 + gap
        lm = [(l, m) for l in range(lmax + 1) for m in range(l + 1)]
        self.l = np.array([l for l, m in lm], float)
        nt, nf = 6 * lmax, 4 * lmax
        ct, w = np.polynomial.legendre.leggauss(nt)
        f = 2 * np.pi * np.arange(nf) / nf
        CT, FI = [x.ravel() for x in np.meshgrid(ct, f, indexing="ij")]
        self.W = np.repeat(w, nf) * 2 * np.pi / nf
        ST = np.sqrt(1 - CT ** 2)
        norm = lambda l, m: np.sqrt((2 * l + 1) / (4 * np.pi) * (1 if m == 0 else 2)
                                    * np.exp(gammaln(l - m + 1) - gammaln(l + m + 1)))
        self.B = np.stack([norm(l, m) * lpmv(m, l, CT) * np.cos(m * FI) for l, m in lm], 1)
        # D = derivative along a rotation about the horizontal spin axis: z d/dx - x d/dz
        cols = []
        for l, m in lm:
            dth = -((l * CT * lpmv(m, l, CT) - (l + m) * lpmv(m, l - 1, CT)) / (-ST)) if l else 0 * CT
            cols.append(norm(l, m) * (np.cos(FI) * dth * np.cos(m * FI)
                                      + CT / ST * np.sin(FI) * m * lpmv(m, l, CT) * np.sin(m * FI)))
        proj = self.B.T * self.W
        self.D = proj @ np.stack(cols, 1)
        # images: potential of the mirrored multipoles, re-expanded about the sphere centre
        T = np.zeros((len(lm),) * 2)
        images = [(-2 * h, True)] if wall else []
        if height is not None:                       # two electrodes: a ladder of images
            K = 60
            images = [(2 * k * height - 2 * h, True) for k in range(-K, K + 1)]
            images += [(2 * k * height, False) for k in range(-K, K + 1) if k]
        for c, mirrored in images:
            zz = CT - c
            r = np.sqrt(ST ** 2 + zz ** 2)
            for j, (l, m) in enumerate(lm):
                sign = -(-1.0) ** (l + m) if mirrored else 1.0
                T[:, j] += sign * (proj @ (norm(l, m) * lpmv(m, l, zz / r) * np.cos(m * FI) / r ** (l + 1)))
        n, I, l = len(lm), np.eye(len(lm)), self.l
        g0 = proj @ (-CT)                            # applied field, per unit E
        K = np.diag(l + 1 + S * l) + (S - 1) * l[:, None] * T
        A_q = np.linalg.inv(K)
        A_E = -A_q @ ((S - 1) * l * g0)
        self.P_q, self.P_E = (I + T) @ A_q, (I + T) @ A_E + g0                    # potential
        self.N_q = (np.diag(l + 1) - l[:, None] * T) @ A_q                        # normal field
        self.N_E = (np.diag(l + 1) - l[:, None] * T) @ A_E - l * g0
        s = np.ones_like(CT) if profile is None else np.clip(profile(h + CT), 0, 1)
        J = (proj * s) @ self.B
        self.J_q, self.J_E = J @ self.N_q, J @ self.N_E
        self.n = n
        self.A_q, self.A_E, self._T, self._J = A_q, A_E, T, J        # for crowds (crowd2.py)
        self.norms, self.index = {k: norm(*k) for k in lm}, {k: i for i, k in enumerate(lm)}

    def external(self, g):
        """Response to an extra outside potential sum g_lm r^l B_lm (columns of g): multipoles,
        surface potential, normal field and charging current, as for the applied field."""
        l = self.l[:, None]
        A = -self.A_q @ ((self.S - 1) * l * g)
        N = (np.diag(self.l + 1) - l * self._T) @ A - l * g
        return A, (np.eye(self.n) + self._T) @ A + g, N, self._J @ N

    def omega(self, q, E):
        N, P = self.N_q @ q + self.N_E * E, self.P_q @ q + self.P_E * E
        return self.push - N @ (self.D @ P) / (8 * np.pi * self.fr)

    def rhs(self, t, y, E):
        q = y[:-1]
        Om = self.omega(q, E)
        return np.append(-Om * (self.D @ q) - self.J_q @ q - self.J_E * E, Om)

    def run(self, E, t_end, y0=None, n_out=4000, seed=0, rtol=1e-7):
        """Returns t, Omega(t), angle(t) and the final state (q, angle)."""
        if y0 is None:                               # rest state plus a small random tilt
            q0 = np.linalg.lstsq(self.J_q, -self.J_E * E, rcond=None)[0]
            y0 = np.append(q0 + 1e-3 * E * np.random.default_rng(seed).standard_normal(self.n), 0.0)
        s = solve_ivp(self.rhs, (0, t_end), y0, args=(E,), rtol=rtol, atol=1e-9,
                      t_eval=np.linspace(0, t_end, n_out), method="LSODA")
        Om = np.array([self.omega(q, E) for q in s.y[:-1].T])
        return s.t, Om, s.y[-1], s.y[:, -1]

    def growth(self, E):
        """Fastest growth rate of a small spin from rest (> 0 means the roller starts)."""
        q0 = np.linalg.lstsq(self.J_q, -self.J_E * E, rcond=None)[0]
        N, P = self.N_q @ q0 + self.N_E * E, self.P_q @ q0 + self.P_E * E
        dOm = -(self.N_q.T @ (self.D @ P) + self.P_q.T @ (self.D.T @ N)) / (8 * np.pi * self.fr)
        return np.linalg.eigvals(-self.J_q - np.outer(self.D @ q0, dOm)).real.max()


def describe(t, Om, th, frac=0.5):
    """Late-time behaviour: mean speed |<Om>|, rms, reversals, frequency, swing per half cycle."""
    k = t >= t[-1] * (1 - frac)
    t, Om, th = t[k], Om[k], th[k]
    flips = np.nonzero(np.diff(np.sign(Om)))[0]
    d = Om - Om.mean()
    ups = np.nonzero((d[:-1] < 0) & (d[1:] >= 0))[0]
    osc = d.std() > 0.02 * np.sqrt(np.mean(Om ** 2)) and len(ups) > 2
    w = 2 * np.pi * (len(ups) - 1) / (t[ups[-1]] - t[ups[0]]) if osc else 0.0
    kind = "rest" if np.abs(Om).max() < 1e-4 else "steady" if not osc else \
        "pulsing" if len(flips) == 0 else "reversing"
    swing = np.degrees(np.mean(np.abs(np.diff(th[flips])))) if len(flips) > 2 else 0.0
    net = abs(th[-1] - th[0]) / np.sum(np.abs(np.diff(th))) if kind != "rest" else 0.0
    return dict(kind=kind, mean=np.abs(Om).mean(), w=w, swing=swing, net=net)
