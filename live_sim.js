// live_sim.js : simulate.py and simulate_kernel.c rewritten for the browser, so E and B can change while it runs.
// P (constants, speed table, starting positions) is filled in by live3d.py from the Python code.
class Live {
  constructor(P, kind, seedless) {
    this.P = P; this.kind = kind;
    const c = P.cases[kind], n = c.n; this.n = n; this.c = c;
    this.x = new Float64Array(2 * n); this.psi = new Float64Array(n); this.sg = new Float64Array(n); this.ph = new Float64Array(n);
    this.osc = new Uint8Array(n); this.vfac = new Float64Array(n); this.z = new Float64Array(n); this.last = null;
    this.sn = new Float64Array(n); this.cs = new Float64Array(n);
    this.x0 = new Float64Array(2 * n); this.F = new Float64Array(2 * n); this.m = new Float64Array(2 * n); this.mz = new Float64Array(n);
    this.H = new Float64Array(2 * n); this.cnt = new Int32Array(n); this.st = new Int32Array(n + 1); this.nb = new Int32Array(n * 200);
    this.near = new Int32Array(n * 200); this.far = new Int32Array(n * 200); this.sn1 = new Int32Array(n + 1); this.sf1 = new Int32Array(n + 1); this.FF = new Float64Array(2 * n);
    const g = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
    if (kind == 'chains') {                                   // jittered grid, some places left empty
      const L = c.Lx, k = Math.ceil(Math.sqrt(n)), s = [...Array(k * k).keys()].sort(() => Math.random() - .5);
      for (let i = 0; i < n; i++) { this.x[2 * i] = (s[i] % k + .5) * L / k; this.x[2 * i + 1] = (Math.floor(s[i] / k) + .5) * L / k; }
    } else for (let i = 0; i < 2 * n; i++) this.x[i] = c.start[i] * 1e-7;
    for (let i = 0; i < n; i++) {
      this.x[2 * i] += (Math.random() - .5) * 1e-6; this.x[2 * i + 1] += (Math.random() - .5) * 1e-6;
      this.psi[i] = kind == 'chains' ? (Math.random() < .5 ? 0 : Math.PI) : Math.random() * 2 * Math.PI;
      this.sg[i] = Math.random() < .5 ? 1 : -1; this.ph[i] = Math.random() * 2 * Math.PI;
      this.z[i] = Math.exp(P.fit.spread * g()); this.vfac[i] = Math.min(1.5, Math.max(.5, 1 + .1 * g()));
    }
    this.t = 0; this.k = 0; this.on = false; this.fresh = true; this.ang = 0; this.setB(c.B); this.setE(0);
  }
  setB(mT, ang) { this.B = mT * 1e-3; if (ang !== undefined) this.ang = ang; this.fieldDue = this.farDue = true; }
  setE(e) {
    const f = this.P.fit, n = this.n, was = this.on; this.e = e; this.on = e > .6;
    if (was && !this.on) this.last = this.sg.slice();
    if (!was && this.on && this.last) {                       // memory rule: most beads restart the other way
      for (let i = 0; i < n; i++) this.sg[i] = Math.random() < f.memory ? -this.last[i] : this.last[i];
      this.last = null;
    }
    const s = this.P.speed, u = Math.min(Math.max((e - .6) / .41, 0), 1) * (s.length - 1), k = Math.min(Math.floor(u), s.length - 2);
    this.V = s[k] + (u - k) * (s[k + 1] - s[k]);
    this.w = Math.min(1, Math.max(0, .35 * (e - .93) / .08)); this.omega = this.P.omega1 * e;
    this.D = f.D1 * Math.pow(Math.max(e - .93, 0) / 1.37, f.nD);
    this.F0 = f.F1 * Math.pow(Math.max((e / .6) ** 2 - 1, 0) / 1.834, f.nF);
    if (!was && this.on) for (let i = 0; i < n; i++) this.osc[i] = Math.random() < this.w ? 1 : 0;
    this.dt = this.c.strong && e > 1.65 ? this.c.strong : this.c.dt; this.kc = .15 * this.P.gam / this.dt; this.fieldDue = this.farDue = true;
  }
  list(rc) {
    const { n, x, nb, st, c } = this, Lx = c.Lx, Ly = c.Ly, r2 = rc * rc; let m = 0;
    if (!Lx) {                                                // open along x: sort by x, so only nearby beads are compared
      const o = this.order || (this.order = Int32Array.from({ length: n }, (_, i) => i)), X = this.sx || (this.sx = new Float64Array(n));
      for (let i = 1; i < n; i++) { const v = o[i], q = x[2 * v]; let k = i - 1; while (k >= 0 && x[2 * o[k]] > q) { o[k + 1] = o[k]; k--; } o[k + 1] = v; }
      const rank = this.rank || (this.rank = new Int32Array(n)); for (let i = 0; i < n; i++) { rank[o[i]] = i; X[i] = x[2 * o[i]]; }
      const h = Ly / 2;
      for (let i = 0; i < n; i++) {
        st[i] = m; const xi = x[2 * i], yi = x[2 * i + 1];
        for (let k = rank[i] + 1; k < n && X[k] - xi < rc; k++) {
          const j = o[k], dx = X[k] - xi; let dy = yi - x[2 * j + 1]; if (Ly) { if (dy > h) dy -= Ly; else if (dy < -h) dy += Ly; }
          if (dx * dx + dy * dy < r2) nb[m++] = j;
        }
      }
    } else for (let i = 0; i < n; i++) {
      st[i] = m; const xi = x[2 * i], yi = x[2 * i + 1];
      for (let j = i + 1; j < n; j++) {
        let dx = xi - x[2 * j]; dx -= Lx * Math.round(dx / Lx); if (dx > rc || dx < -rc) continue;
        let dy = yi - x[2 * j + 1]; dy -= Ly * Math.round(dy / Ly);
        if (dx * dx + dy * dy < r2) nb[m++] = j;
      }
    }
    st[n] = m; if (m >= nb.length) throw Error('beads too close together');
    // near pairs are summed every step, far pairs (weak, slowly changing) every fifth
    const lim = (2.5 * 2 * this.P.a) ** 2; let a = 0, b = 0;
    for (let i = 0; i < n; i++) {
      this.sn1[i] = a; this.sf1[i] = b;
      for (let p = st[i]; p < st[i + 1]; p++) {
        const j = nb[p]; let dx = x[2 * i] - x[2 * j], dy = x[2 * i + 1] - x[2 * j + 1];
        if (Lx) dx -= Lx * Math.round(dx / Lx); if (Ly) dy -= Ly * Math.round(dy / Ly);
        if (dx * dx + dy * dy < lim) this.near[a++] = j; else this.far[b++] = j;
      }
    }
    this.sn1[n] = a; this.sf1[n] = b; this.farDue = true;
  }
  run(steps) {
    const { P, n, c, x, psi, sg, osc, ph, vfac, z, sn, cs, x0, F, m, mz, H, cnt, st, nb } = this, f = P.fit;
    const a = P.a, d0 = 2 * a, rc = 4 * d0, skin = 1.4 * d0, lim = skin * skin / 4, dt = this.dt, gam = P.gam, kc = this.kc, on = this.on;
    const Lx = c.Lx, Ly = c.Ly, W = c.W, code = c.code, ms = P.ms, kf = P.kfk , kick = on ? Math.sqrt(6 * this.D * dt) : 0;
    const every = Math.max(1, Math.round(1e-3 / dt)), turn = Math.max(1, Math.round(1e-4 / dt)), FF = this.FF, F0 = on ? this.F0 : 0;
    const s = this.B / c.Bref, G = c.G * s, B0 = this.B, kt = P.ktrap * s, Gr = P.Gr * s, bx = this.B * Math.cos(this.ang), by = this.B * Math.sin(this.ang);
    for (let q = 0; q < steps; q++, this.k++) {
      let big = 0;
      if (!this.fresh) for (let i = 0; i < n; i++) {
        let dx = x[2 * i] - x0[2 * i], dy = x[2 * i + 1] - x0[2 * i + 1]; const r = dx * dx + dy * dy; if (r > big) big = r;
      }
      if (!(big < 1)) throw Error('the run blew up');
      if (this.fresh || big > lim) {
        for (let i = 0; i < n; i++) { if (Lx) x[2 * i] -= Lx * Math.floor(x[2 * i] / Lx); if (Ly) x[2 * i + 1] -= Ly * Math.floor(x[2 * i + 1] / Ly); }
        this.list(rc + skin); x0.set(x); this.fresh = false;
      }
      const due = this.fieldDue || this.k % turn == 0; this.fieldDue = false;
      for (let i = 0; i < n; i++) {
        const X = x[2 * i], Y = x[2 * i + 1]; let Bx = 0, By = 0, Bz = 0, fx = 0, fy = 0;
        if (code == 0) { Bx = bx; By = by; }
        else if (code == 1) { Bx = Gr * X; By = Gr * Y; fx = -kt * X; fy = -kt * Y; }
        else { const b = Math.max(B0 - G * X, 0); if (code == 2) Bz = b; else if (code == 3) By = b; else Bx = b; fx = -G * ms * kf * b / (ms + kf * b); }
        const p2 = Bx * Bx + By * By, k = ms * kf / (ms + kf * Math.sqrt(p2 + Bz * Bz));
        m[2 * i] = k * Bx; m[2 * i + 1] = k * By; mz[i] = k * Bz;
        if (due) {
          if (p2 > 0) {
            const phi = Math.atan2(By, Bx); let e = psi[i] - phi; e -= Math.PI * Math.round(e / Math.PI);
            psi[i] += Math.atan(Math.tan(e) * Math.exp(-P.gpsi * k * p2 * dt * turn)) - e;
          }
          sn[i] = Math.sin(psi[i]); cs[i] = Math.cos(psi[i]);
        }
        if (W) { if (X < a) fx += kc * (a - X); if (X > W - a) fx -= kc * (X - W + a); }
        F[2 * i] = fx; F[2 * i + 1] = fy;
      }
      this.pairs(this.sn1, this.near, F, F0);
      if (this.farDue || this.k % 5 == 0) { FF.fill(0); this.pairs(this.sf1, this.far, FF, F0); this.farDue = false; }
      for (let i = 0; i < 2 * n; i++) F[i] += FF[i];
      if (on && this.k % every == 0) this.rules(every * dt, f);
      for (let i = 0; i < n; i++) {
        let vx = F[2 * i] / gam, vy = F[2 * i + 1] / gam;
        if (on) {
          ph[i] += this.omega * vfac[i] * dt;
          const v = this.V * vfac[i] * (osc[i] ? Math.cos(ph[i]) : sg[i]); vx += v * sn[i]; vy -= v * cs[i];
        }
        x[2 * i] += vx * dt; x[2 * i + 1] += vy * dt;
        // even random kicks with the right variance: many small steps add up to the same random motion
        if (kick) { x[2 * i] += kick * (2 * Math.random() - 1); x[2 * i + 1] += kick * (2 * Math.random() - 1); }
      }
      this.t += dt;
    }
  }
  pairs(st, nb, F, F0) {                                      // contact, repulsion and magnetic force of each listed pair
    const { P, n, c, x, z, m, mz, kc } = this, d0 = 2 * P.a, d4 = d0 * d0 * d0 * d0, rc2 = 16 * d0 * d0, Lx = c.Lx, Ly = c.Ly;
    for (let i = 0; i < n; i++) {
      const xi = x[2 * i], yi = x[2 * i + 1], mxi = m[2 * i], myi = m[2 * i + 1], mzi = mz[i], zi = z[i]; let fxi = 0, fyi = 0;
      for (let p = st[i], e = st[i + 1]; p < e; p++) {
        const j = nb[p]; let dx = xi - x[2 * j], dy = yi - x[2 * j + 1];
        if (Lx) { if (dx > Lx / 2) dx -= Lx; else if (dx < -Lx / 2) dx += Lx; }
        if (Ly) { if (dy > Ly / 2) dy -= Ly; else if (dy < -Ly / 2) dy += Ly; }
        const r2 = dx * dx + dy * dy; if (r2 > rc2) continue;
        const r = Math.sqrt(r2) + 1e-15, ux = dx / r, uy = dy / r, h2 = r > d0 ? r2 : d0 * d0, h4 = 1 / (h2 * h2);
        let fr = .5 * F0 * (zi + z[j]) * d4 * h4; if (r < d0) fr += kc * (d0 - r);
        const mxj = m[2 * j], myj = m[2 * j + 1], mi = mxi * ux + myi * uy, mj = mxj * ux + myj * uy, mm = mxi * mxj + myi * myj + mzi * mz[j];
        const k = 3e-7 * h4, w = fr + k * (mm - 5 * mi * mj), fx = k * (mi * mxj + mj * mxi) + w * ux, fy = k * (mi * myj + mj * myi) + w * uy;
        fxi += fx; fyi += fy; F[2 * j] -= fx; F[2 * j + 1] -= fy;
      }
      F[2 * i] += fxi; F[2 * i + 1] += fyi;
    }
  }
  rules(T, f) {                                               // crowd rule and twitching, once per millisecond
    const { n, c, x, sg, osc, ph, sn, cs, H, cnt, st, nb } = this, Lx = c.Lx, Ly = c.Ly, R2 = (f.r_al * 2 * this.P.a) ** 2, w = this.w; let M = 0;
    H.fill(0); cnt.fill(0);
    for (let i = 0; i < n; i++) for (let p = st[i]; p < st[i + 1]; p++) {
      const j = nb[p]; let dx = x[2 * i] - x[2 * j], dy = x[2 * i + 1] - x[2 * j + 1];
      if (Lx) dx -= Lx * Math.round(dx / Lx); if (Ly) dy -= Ly * Math.round(dy / Ly);
      if (dx * dx + dy * dy > R2) continue;
      cnt[i]++; cnt[j]++; H[2 * i] += sg[j] * sn[j]; H[2 * i + 1] -= sg[j] * cs[j]; H[2 * j] += sg[i] * sn[i]; H[2 * j + 1] -= sg[i] * cs[i];
    }
    const rad = i => (x[2 * i] * cs[i] + x[2 * i + 1] * sn[i]) / (Math.hypot(x[2 * i], x[2 * i + 1]) + 1e-15);
    if (c.code == 1) { for (let i = 0; i < n; i++) M -= sg[i] * rad(i); M /= n; }
    for (let i = 0; i < n; i++) {
      const u = Math.random(), flip = () => Math.random() < .5 ? 1 : -1;
      if (cnt[i] >= f.n_crowd) {
        osc[i] = 0;
        if (u < f.k_al * T) sg[i] = Math.random() < f.noise ? flip() : (H[2 * i] * sn[i] - H[2 * i + 1] * cs[i]) / cnt[i] - (c.code == 1 ? f.g_all * M * rad(i) : 0) >= 0 ? 1 : -1;
      } else if (w >= 1) osc[i] = 1;
      else if (osc[i]) { if (u < T / .5) { osc[i] = 0; sg[i] = flip(); } }
      else if (u < T / .5 * w / (1 - w)) { osc[i] = 1; ph[i] = sg[i] > 0 ? 0 : Math.PI; }
    }
  }
  measure() {                                                 // chained share [%], or depth holding 90% of the beads [um]
    const { n, x, c, kind } = this;
    if (kind == 'chains') {
      const p = [...Array(n).keys()], root = i => { while (p[i] != i) i = p[i] = p[p[i]]; return i; }, r2 = (2.5 * this.P.a) ** 2, size = {};
      for (let i = 0; i < n; i++) for (let j = 0; j < i; j++) {
        let dx = x[2 * i] - x[2 * j], dy = x[2 * i + 1] - x[2 * j + 1]; dx -= c.Lx * Math.round(dx / c.Lx); dy -= c.Ly * Math.round(dy / c.Ly);
        if (dx * dx + dy * dy < r2) p[root(i)] = root(j);
      }
      for (let i = 0; i < n; i++) size[root(i)] = (size[root(i)] || 0) + 1;
      return 100 * Object.values(size).filter(s => s > 2).reduce((a, b) => a + b, 0) / n;
    }
    if (kind == 'vortex') return 0;
    return [...Array(n).keys()].map(i => x[2 * i]).sort((a, b) => a - b)[Math.floor(.9 * (n - 1))] * 1e6;
  }
}
