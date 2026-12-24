"""
live3d.py : builds live3d.html, a page that runs the fitted simulation live in 3D with sliders for E and B.
Constants, fitted settings and settled starting positions are taken from simulate.py and view3d_data.npz.

Run:  python3 live3d.py
"""
import json
import os
import numpy as np
import quincke_core as q
import simulate as S

HERE = os.path.dirname(os.path.abspath(__file__))


def constants():
    D = np.load(os.path.join(HERE, "view3d_data.npz"))
    start = lambda k: np.round(D[k][0].astype(float) * 1e7).astype(int).ravel().tolist()      # 0.1 um
    case = lambda code, n, B, Bref, dt, **k: dict(dict(code=code, n=n, B=B, Bref=Bref * 1e-3, dt=dt, G=0, Lx=0, Ly=0, W=0), **k)
    pile = lambda f, code, B, G, strong=2e-5: case(code, S.N_PILE[f], B, B, 1e-5, strong=strong, G=G, Ly=S.WIDTH, W=1200e-6, start=start(f"{f}_2.3"))
    return dict(a=q.a, gam=q.gamma_t, ms=q.m_s, kfk=q.k_FK, gpsi=q.alpha_aniso / q.zeta_z, ktrap=1e-9 / 600e-6, Gr=0.020 / 600e-6,
                omega1=0.09 * 1e6 / q.E_Q_bulk / q.tau, fit=S.FIT, speed=[S.speed(e) for e in np.linspace(0.6, 1.01, 83)],
                cases={"vortex": case(1, 600, 20, 20, 1.5e-4, strong=5e-5, start=start("vortex_1.2")),
                       "chains": case(0, S.N_CHAIN, 8, 8, 1e-4, strong=4e-5, Lx=S.L_CHAIN, Ly=S.L_CHAIN),
                       "3A": pile("3A", 2, 190, 25.0), "3B": pile("3B", 3, 190, 25.0), "3C": pile("3C", 4, 435, 50.0, 1.5e-5)})


if __name__ == "__main__":
    P = json.dumps(constants(), separators=(",", ":"))
    open(os.path.join(HERE, "__pycache__", "live_constants.json"), "w").write(P)          # for tests
    if os.path.exists(os.path.join(HERE, "live3d_template.html")):
        t = open(os.path.join(HERE, "live3d_template.html")).read()
        t = t.replace("/*SIM*/", open(os.path.join(HERE, "live_sim.js")).read()).replace("/*P*/{}", P)
        open(os.path.join(HERE, "live3d.html"), "w").write(t)
        print(f"live3d.html: {len(t) / 1e3:.0f} kB")
