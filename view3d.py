"""
view3d.py : records runs of simulate.py and packs them into one 3D page, view3d.html.

Run:  python3 view3d.py          run the simulations again (about 3 min), then build the page
      python3 view3d.py page     rebuild the page from the saved runs
"""
import base64
import gzip
import json
import multiprocessing as mp
import os
import sys
import numpy as np
import quincke_core as q
import simulate as S

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "view3d_data.npz")
SEED = 41


def record(job):
    kind, e = job
    rng = np.random.default_rng(SEED)
    X = []
    if kind == "chains":                        # 30 s with the magnet, 8 s without
        L = S.L_CHAIN
        s = S.Sim(S.grid(S.N_CHAIN, L, L, rng), e, B=8e-3, box=(L, L), seed=SEED)
        X.append(s.pos.copy())
        for k in range(380):
            if k == 300: s.p.B0 = 0.0
            X.append(s.run(0.1).copy())
    elif kind == "vortex":                      # drive on 5 s, off 3 s, three times
        side = 28e-6 * np.sqrt(600)
        s = S.Sim(S.grid(600, side, side, rng, -side / 2, -side / 2), 0.0, kind="trap", seed=SEED)
        s.last = None; s.run(3.0); X.append(s.pos.copy())
        for _ in range(3):
            for drive, n in ((e, 100), (0.0, 60)):
                s.set_drive(drive)
                X += [s.run(0.05).copy() for _ in range(n)]
    else:                                       # settle, then 0.3 s off, 2 s on, 1 s off (fine steps: beads move fast)
        s = S.Sim(S.grid(S.N_PILE[kind], 1150e-6, S.WIDTH, rng, x0=q.a), 0.0, kind=kind, box=(0, S.WIDTH), W=1200e-6, seed=SEED, dt=1e-5)
        s.last = None; s.run(2.0); X.append(s.pos.copy())
        for drive, n in ((0.0, 60), (e, 400), (0.0, 200)):
            s.set_drive(drive)
            X += [s.run(0.005).copy() for _ in range(n)]
    return np.array(X, np.float32)


JOBS = [("vortex", 1.2), ("3A", 2.3), ("3C", 2.3), ("3B", 1.2), ("3B", 1.9), ("3B", 2.3)] + [("chains", e) for e in S.E_CHAIN]


def page():
    D = np.load(DATA)
    runs, blob = [], b""
    for kind, e in JOBS:
        X = D[f"{kind}_{e}"].astype(float) * 1e6                        # um
        if kind == "chains": box = [S.L_CHAIN * 1e6] * 2; X = np.mod(X, box[0]); X = np.minimum(X, box[0] - 0.05)
        elif kind == "vortex": box = [0, 0]
        else: box = [0, S.WIDTH * 1e6]
        I = np.round(X * 20).astype(np.int16)                           # steps of 0.05 um
        assert np.abs(I / 20 - X).max() < 0.03
        runs.append(dict(kind=kind, e=e, n=X.shape[1], frames=X.shape[0], at=len(blob), box=box,
                         dt={"chains": 0.1, "vortex": 0.05}.get(kind, 0.005)))
        blob += I.tobytes()
    t = open(os.path.join(HERE, "view3d_template.html")).read()
    t = t.replace("/*RUNS*/[]", json.dumps(runs)).replace("/*BLOB*/", base64.b64encode(gzip.compress(blob, 9)).decode())
    open(os.path.join(HERE, "view3d.html"), "w").write(t)
    print(f"view3d.html: {len(t) / 1e6:.1f} MB, {len(runs)} runs")


if __name__ == "__main__":
    if sys.argv[1:] != ["page"]:
        with mp.Pool(min(10, mp.cpu_count())) as pool:
            np.savez_compressed(DATA, **{f"{k}_{e}": x for (k, e), x in zip(JOBS, pool.map(record, JOBS, chunksize=1))})
    if os.path.exists(os.path.join(HERE, "view3d_template.html")): page()
