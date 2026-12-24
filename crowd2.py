"""
crowd2.py : crowd of beads with their own surface charge, version 2 (stage 9).

Same idea as crowd_model.py, with the missing pieces added. Each can be switched off:
  flow    beads turn each other through the oil, now between two plates (both electrodes)
  adv     the same flow also carries beads along
  field   the electric field of neighbours (charge, dipole, all images in both electrodes)
          changes how a bead charges, up to l = 3 around each bead
  fel     force between beads from their actual charges, replacing the assumed steady dipole
          (and with fspin = 0, also the two fitted settings of stage 5)
The time stepping is in crowd_kernel.c, compiled here with gcc on first use.

Correction to stage 8: near the wall a bead needs `fr` (1.45) times more torque to spin, so it
stirs the oil 1.45 times harder. Stage 8 left this out: its coupling 1.45 is flow = 1 here
(for one wall).
"""
import ctypes
import hashlib
import os
import subprocess
import numpy as np
from scipy.special import j0, j1, k0, lpmv
import quincke_core as q
import stage5_chain_tuning as s5
import stage7_twitch_cause as s7
from electrode_model import Roller

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "crowd_kernel.c")
LM = [(l, m) for l in (1, 2, 3) for m in range(l + 1)]
F_UNIT = 4 * np.pi * q.eps_m * (s7.E_U * q.a) ** 2          # force unit of the bead model [N]


def _lib():
    tag = hashlib.md5(open(SRC, "rb").read()).hexdigest()[:10]
    so = os.path.join(HERE, "__pycache__", f"crowd_kernel_{tag}.so")
    if not os.path.exists(so):
        os.makedirs(os.path.dirname(so), exist_ok=True)
        tmp = so + f".{os.getpid()}"
        subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-fno-finite-math-only", "-shared", "-fPIC",
                        SRC, "-o", tmp, "-lm"], check=True)
        os.replace(tmp, so)
    return ctypes.CDLL(so)


INTS = ["n", "nl", "rows", "nt", "kind", "on", "sub", "elec", "fel_on"]
DBLS = ["dt", "h", "E", "a", "rcut", "r0", "dr", "cflow", "cadv", "frdrag", "roll", "V0", "gamma_t", "kc", "ms", "kfk",
        "alpha", "zeta_z", "fel", "fspin", "Bx", "By", "G", "B0", "ktrap", "Gr", "wall", "Lx", "Ly", "dipz",
        "dipxy_unused", "legacy"]


class Par(ctypes.Structure):
    _fields_ = [(k, ctypes.c_int) for k in INTS] + [(k, ctypes.c_double) for k in DBLS]


# ------------------------------------------------------------------ flow between two plates
def flow_tables(r, h, H, kmax=14.0, nk=4000):
    """Point torque 8 pi mu L at height h between no-slip plates at 0 and H, seen at height h.

    Returns turning rate along and across (as turning_table in crowd_model.py) and velocity
    along and across the pair line, for a source whose L x z points along / across it.
    """
    k = (np.arange(nk) + 0.5) * kmax / nk; dk = kmax / nk
    eh, eH = np.exp(-k * h), np.exp(-k * (H - h)); p2 = 2 * np.pi
    X = np.exp(-k * H)
    # V'' = k^2 V, V(0) = -2 pi e^-kh, V(H) = +2 pi e^-k(H-h);  V = A e^-kz + B e^-k(H-z)
    v0, vH = -p2 * eh, p2 * eH
    A = (v0 - X * vH) / (1 - X * X); B = (vH - X * v0) / (1 - X * X)
    V, Vz = A * eh + B * eH, k * (-A * eh + B * eH)
    # W = (a + b z) e^-kz + (c + d (H-z)) e^-k(H-z);  W = -k g, W' = -k g_z on the plates
    M = np.zeros((nk, 4, 4)); rhs = np.zeros((nk, 4))
    M[:, 0] = np.stack([1 + 0 * k, 0 * k, X, H * X], 1)
    M[:, 1] = np.stack([X, H * X, 1 + 0 * k, 0 * k], 1)
    M[:, 2] = np.stack([-k, 1 + 0 * k, k * X, (k * H - 1) * X], 1)
    M[:, 3] = np.stack([-k * X, (1 - k * H) * X, k, -1 + 0 * k], 1)
    rhs[:, 0], rhs[:, 1], rhs[:, 2], rhs[:, 3] = -p2 * eh, -p2 * eH, -k * p2 * eh, k * p2 * eH
    a, b, c, d = np.linalg.solve(M, rhs[..., None])[..., 0].T
    s = H - h
    W = (a + b * h) * eh + (c + d * s) * eH
    W1 = (b - k * (a + b * h)) * eh + (-d + k * (c + d * s)) * eH
    W2 = (-2 * k * b + k * k * (a + b * h)) * eh + (-2 * k * d + k * k * (c + d * s)) * eH
    kr = np.outer(r, k); J0, J1r = j0(kr), j1(kr) / kr
    inv = lambda al, be: ((J0 - J1r) * al + J1r * be) @ (k * dk) / (2 * np.pi)
    al, be = -Vz / 2, 0.5 * (k * W - W2 / k)
    ua, ub = -W1 / k, -V
    return (inv(al, be) + 1 / r ** 3, inv(be, al) - 0.5 / r ** 3, inv(ua, ub), inv(ub, ua))


# ------------------------------------------------------------------ electric Green function
def green(rho, z, zs, H, dz=0, dzs=0, nmax=60):
    """Potential of a unit charge at height zs between grounded plates (1/r far from them),
    or its derivatives in z and zs. Needs rho not too small."""
    m = np.arange(1, nmax + 1); w = m * np.pi / H
    f = lambda x, d: np.sin(np.multiply.outer(x, w)) if d == 0 else w * np.cos(np.multiply.outer(x, w))
    return 4 / H * np.sum(f(z, dz) * f(zs, dzs) * k0(np.multiply.outer(rho, w)), -1)


def neighbour_field(rs, h, H, nt=24, nf=48):
    """Potential around a bead at the origin due to a source at distance r on its -x side (so the
    unit vector source -> target is +x), as coefficients of r^l B_lm. Sources: unit charge,
    dipole along x, along y, along z."""
    ct, w = np.polynomial.legendre.leggauss(nt); f = 2 * np.pi * (np.arange(nf) + 0.5) / nf
    CT, FI = [x.ravel() for x in np.meshgrid(ct, f, indexing="ij")]
    W = np.repeat(w, nf) * 2 * np.pi / nf; ST = np.sqrt(1 - CT ** 2)
    R = Roller(q.S, h - 1, lmax=3)                          # only for its normalisation
    norm = R.norms
    x, y, z = ST * np.cos(FI), ST * np.sin(FI), CT + h
    e, out = 1e-3, np.zeros((len(rs), 4, len(LM)))
    Pc = np.stack([norm[l, m] * lpmv(m, l, CT) * np.cos(m * FI) for l, m in LM], 1) * W[:, None]
    Ps = np.stack([norm[l, m] * lpmv(m, l, CT) * np.sin(m * FI) for l, m in LM], 1) * W[:, None]
    for n, r in enumerate(rs):
        G = lambda sx, sy, d=0: green(np.hypot(x - sx, y - sy), z, h, H, 0, d)
        out[n, 0] = G(-r, 0) @ Pc
        out[n, 1] = (G(-r + e, 0) - G(-r - e, 0)) / (2 * e) @ Pc
        out[n, 2] = (G(-r, e) - G(-r, -e)) / (2 * e) @ Ps
        out[n, 3] = G(-r, 0, 1) @ Pc
    return out


def force_tables(r, h, H):
    """Radial functions of the pair energy (see crowd_kernel.c) and their slopes."""
    e = 1e-3
    g = lambda dz, dzs: (lambda x: green(x, h, h, H, dz, dzs))
    d1 = lambda f: (f(r + e) - f(r - e)) / (2 * e)
    d2 = lambda f: (f(r + e) - 2 * f(r) + f(r - e)) / e ** 2
    G, Gz, Gzz = g(0, 0), g(0, 1), g(1, 1)
    f5, f6 = d2(G), d1(G) / r
    slope = lambda y: np.gradient(y, r, edge_order=2)
    return np.array([d1(G), d1(Gz), d1(Gzz), d1(G), d1(Gz), f5, f6, d2(Gz), slope(f5), slope(f6)])


_TABLES = {}


def tables(h, H, rcut):
    key = (h, H, rcut)
    if key not in _TABLES:
        r = np.arange(1.9, rcut + 0.1, 0.05)
        near = np.minimum(r, 9.0)
        _TABLES[key] = r, np.vstack([flow_tables(r, h, H), force_tables(r, h, H)]).T.copy(), neighbour_field(near, h, H)
    return _TABLES[key]


# ------------------------------------------------------------------ the crowd
class Crowd2:
    def __init__(self, pos, psi, E, dt, rng, flow=1.0, adv=1.0, field=1.0, fel=1.0, fspin=0.0, gap=0.1, fr=1.45,
                 cell=s7.CELL, lmax=5, sub=2, rcut=12.0, kc=0.3, profile="linear2", S=None, box=(0, 0), wall=0.0, **B):
        """E in V/m, positions (n, 2) in m. B: kind and its numbers (see crowd_kernel.c)."""
        self.lib = _lib()
        prof = None if profile == "even" else (lambda z: z / (2 + gap))
        self.r = r = Roller(S or q.S, gap, fr, prof, cell, lmax)
        self.pos, self.psi = np.array(pos, float)[:, :2].copy(), np.array(psi, float).copy()
        self.n, self.E, self.rng = len(self.pos), E / s7.E_U, rng
        rt, tab, gtab = tables(1 + gap, cell, rcut)
        nl = r.n
        D = r.D
        col = lambda N, P, J, Dq, A: np.vstack([N, D @ P, Dq, J, A])
        # source multipoles as physical charge, p_z, p_x
        nn = r.norms; iA = [r.index[0, 0], r.index[1, 0], r.index[1, 1]]
        fac = np.array([nn[0, 0], nn[1, 0], -nn[1, 1]])[:, None]
        Mq = col(r.N_q, r.P_q, r.J_q, D, fac * r.A_q[iA])
        ME = col(r.N_E[:, None], r.P_E[:, None], r.J_E[:, None], np.zeros((nl, 1)), fac * r.A_E[iA][:, None])
        g = np.zeros((nl, len(LM)))
        for c, lm in enumerate(LM):
            g[r.index[lm], c] = field
        Ag, Pg, Ng, Jg = r.external(g)
        Mg = col(Ng, Pg, Jg, np.zeros((nl, len(LM))), fac * Ag[iA])
        self.M = np.asfortranarray(np.hstack([Mq, ME, Mg])).ravel(order="F").copy()
        self.tab, self.gtab = np.ascontiguousarray(tab), np.ascontiguousarray(gtab)
        y = None
        for e in np.linspace(0.5e6, max(E, 0.5e6), 5):
            y = r.run(e / s7.E_U, 60, y, n_out=50)[3]
        self.roll_state = y[:-1].copy(); self.roll = r.omega(self.roll_state, max(E, 0.5e6) / s7.E_U)
        self.rest = np.linalg.lstsq(r.J_q, -r.J_E * self.E, rcond=None)[0]
        self.size = np.linalg.norm(self.rest) + 1e-300
        self.Q, self.A = np.zeros((self.n, nl)), np.zeros((self.n, 3))
        p = self.p = Par()
        for k, v in dict(n=self.n, nl=nl, rows=4 * nl + 3, nt=len(rt), on=1, sub=sub, elec=int(field != 0), dt=dt,
                         h=dt / s7.T_U / sub, E=self.E, a=q.a, rcut=rcut, r0=rt[0], dr=rt[1] - rt[0], cflow=flow,
                         cadv=adv / s7.T_U, frdrag=fr, roll=self.roll, V0=q.steady_speed(E), gamma_t=q.gamma_t,
                         kc=kc * q.gamma_t / dt, ms=q.m_s, kfk=q.k_FK, alpha=q.alpha_aniso, zeta_z=q.zeta_z,
                         fel=fel * F_UNIT, fspin=fspin * s5.K_SPIN * max((E / q.E_Q_measured) ** 2 - 1, 0) / q.tau ** 2,
                         Lx=box[0], Ly=box[1], wall=wall, **B).items():
            setattr(p, k, v)

    def advance(self, steps, on=True):
        """Returns mean spin and mean |spin| of each bead over these steps, in units of steady rolling."""
        p = self.p; p.on = int(on); p.E = self.E if on else 0.0
        if on:                                               # tiny random charge, so no bead sits at exact rest
            self.Q += 1e-3 * self.size * self.rng.standard_normal(self.Q.shape)
        elif np.abs(self.Q).max() < 1e-9 * self.size:
            self.Q[:] = 0.0; self.A[:] = 0.0
        m, s = np.zeros(self.n), np.zeros(self.n)
        self.F = np.zeros((self.n, 2))
        P = lambda x: x.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        bad = self.lib.advance(ctypes.byref(p), int(steps), P(self.pos), P(self.psi), P(self.Q), P(self.A), P(self.M),
                               P(self.tab), P(self.gtab), P(m), P(s), P(self.F))
        if bad:
            raise FloatingPointError("the run blew up: use a smaller step")
        return m, s
