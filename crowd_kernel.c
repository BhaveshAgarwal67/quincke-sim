/* crowd_kernel.c : time stepping for crowd2.py (compiled automatically by it).
   Lengths in SI for positions, bead-model units inside. See crowd2.py for the physics. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define NG 9      /* harmonics of the neighbours' field kept: l = 1..3, m = 0..l */
#define NF 14     /* radial force/flow tables */
#define RNEAR 6.0 /* electric effects of neighbours fall as exp(-pi r / cell height): cut here [a] */

typedef struct {
  int n, nl, rows, nt, kind, on, sub, elec, fel_on;
  double dt, h, E, a, rcut, r0, dr, cflow, cadv, frdrag, roll, V0, gamma_t, kc, ms, kfk, alpha, zeta_z;
  double fel, fspin, Bx, By, G, B0, ktrap, Gr, wall, Lx, Ly, dipz, dipxy_unused, legacy;
} Par;

static const int GM[NG] = {0,1,0,1,2,0,1,2,3};

static inline double wrap(double d, double L){ return L > 0 ? d - L*floor(d/L + 0.5) : d; }

/* M: (4 nl + 3) x (nl + 1 + NG), column-major. rows: N, D P, D q, J, A(3) */
static void rates(const Par *p, const double *M, const double *Q, double *A, int np, const int *pi, const int *pj,
                  int nn, const int *near, const double *gt, const double *wp, double *dQ, double *Om, double *own, double *Y, double *g)
{
  int n = p->n, nl = p->nl, R = p->rows;
  memset(g, 0, sizeof(double)*n*NG);
  if (p->elec) for (int u = 0; u < nn; u++) {              /* gt: 2 x NG x 3 numbers per near pair */
    const double *t = gt + 2*NG*3*u; int k = near[u], i = pi[k], j = pj[k];
    for (int s = 0; s < 3; s++) { double ai = A[3*i+s], aj = A[3*j+s];
      for (int m = 0; m < NG; m++) { g[NG*i+m] += t[NG*s+m]*aj; g[NG*j+m] += t[NG*(3+s)+m]*ai; } }
  }
  for (int i = 0; i < n; i++) {
    double *restrict y = Y; const double *q = Q + nl*i;
    for (int r = 0; r < R; r++) y[r] = M[R*nl + r]*p->E;
    for (int c = 0; c < nl; c++) { double v = q[c]; const double *m = M + R*c; for (int r = 0; r < R; r++) y[r] += m[r]*v; }
    if (p->elec) for (int c = 0; c < NG; c++) { double v = g[NG*i+c]; const double *m = M + R*(nl+1+c); for (int r = 0; r < R; r++) y[r] += m[r]*v; }
    double t = 0; for (int r = 0; r < nl; r++) t += y[r]*y[nl+r];
    own[i] = -t/(8*M_PI*p->frdrag); Om[i] = own[i];
    for (int r = 0; r < nl; r++) { dQ[nl*i+r] = y[2*nl+r]; dQ[nl*i+r + nl*n] = y[3*nl+r]; }
    for (int s = 0; s < 3; s++) A[3*i+s] = y[4*nl+s];
  }
  if (p->cflow != 0) for (int k = 0; k < np; k++) { Om[pi[k]] += wp[k]*own[pj[k]]; Om[pj[k]] += wp[k]*own[pi[k]]; }
  for (int i = 0; i < n; i++) for (int r = 0; r < nl; r++) dQ[nl*i+r] = -Om[i]*dQ[nl*i+r] - dQ[nl*i+r + nl*n];
}

/* tab: nt rows of NF columns; gtab: nt x 4 x NG (sources: charge, p along pair, p across pair, p_z) */
int advance(const Par *p, int steps, double *pos, double *psi, double *Q, double *A, const double *M,
            const double *tab, const double *gtab, double *meanS, double *absS, double *sumF)
{
  int n = p->n, nl = p->nl, cap = 64*n + 1000, np = 0, nn = 0, ncap = 16*n + 100, bad = 0;
  int *pi = malloc(sizeof(int)*cap), *pj = malloc(sizeof(int)*cap);
  int *near = malloc(sizeof(int)*ncap);
  double *cp = malloc(sizeof(double)*n), *sp = malloc(sizeof(double)*n);
  double *wp = malloc(sizeof(double)*cap), *gt = malloc(sizeof(double)*ncap*2*NG*3), *geo = malloc(sizeof(double)*cap*4);
  double *k1 = malloc(sizeof(double)*2*nl*n*4), *Qt = malloc(sizeof(double)*nl*n), *Y = malloc(sizeof(double)*(p->rows+8)),
         *g = malloc(sizeof(double)*n*NG), *Om = malloc(sizeof(double)*n), *own = malloc(sizeof(double)*n),
         *s = malloc(sizeof(double)*n), *so = malloc(sizeof(double)*n), *F = malloc(sizeof(double)*2*n), *U = malloc(sizeof(double)*2*n), *mm = malloc(sizeof(double)*3*n);
  double *k2 = k1 + 2*nl*n, *k3 = k2 + 2*nl*n, *k4 = k3 + 2*nl*n;
  double a = p->a, rc2 = p->rcut*p->rcut*a*a;
  memset(meanS, 0, sizeof(double)*n); memset(absS, 0, sizeof(double)*n);
  for (int st = 0; st < steps && !bad; st++) {
    np = 0;
    for (int i = 0; i < n; i++) for (int j = i+1; j < n; j++) {
      double dx = wrap(pos[2*i]-pos[2*j], p->Lx), dy = wrap(pos[2*i+1]-pos[2*j+1], p->Ly), r2 = dx*dx + dy*dy;
      if (r2 < rc2) {
        if (np == cap) { cap *= 2; pi = realloc(pi, sizeof(int)*cap); pj = realloc(pj, sizeof(int)*cap); wp = realloc(wp, sizeof(double)*cap);
          geo = realloc(geo, sizeof(double)*cap*4); }
        double r = sqrt(r2) + 1e-30; pi[np] = i; pj[np] = j; geo[4*np] = dx/r; geo[4*np+1] = dy/r; geo[4*np+2] = r; np++; } }
    /* pair coefficients. Bead frame: x = rolling direction t = (sin psi, -cos psi), y = spin axis e = (cos psi, sin psi) */
    for (int i = 0; i < n; i++) { cp[i] = cos(psi[i]); sp[i] = sin(psi[i]); }
    nn = 0;
    for (int k = 0; k < np; k++) {
      int i = pi[k], j = pj[k]; double *G = geo + 4*k, dx = G[0], dy = G[1];
      double x = (fmax(G[2]/a, 2.0) - p->r0)/p->dr; int c = (int)x; if (c > p->nt-2) c = p->nt-2; double f = x - c;
      G[3] = c + f;
      const double *T = tab + NF*c;
      #define TT(q) ((1-f)*T[q] + f*T[q+NF])
      double ei = cp[i]*dx + sp[i]*dy, ej = cp[j]*dx + sp[j]*dy, cc = cp[i]*cp[j] + sp[i]*sp[j];
      wp[k] = p->cflow*p->frdrag*(TT(0)*ei*ej + TT(1)*(cc - ei*ej));
      if (!p->elec || G[2]/a > RNEAR) continue;
      if (nn == ncap) { ncap *= 2; near = realloc(near, sizeof(int)*ncap); gt = realloc(gt, sizeof(double)*ncap*2*NG*3); }
      double *t = gt + 2*NG*3*nn; near[nn++] = k;
      const double *GT = gtab + 4*NG*c;
      for (int w = 0; w < 2; w++) {                       /* w = 0: j acts on i; 1: i acts on j */
        double sg = w ? -1 : 1, ctt = w ? cp[j] : cp[i], stt = w ? sp[j] : sp[i], cts = w ? cp[i] : cp[j], sts = w ? sp[i] : sp[j];
        double X = sg*dx, Yy = sg*dy;                     /* unit vector source -> target */
        double ct = stt*X - ctt*Yy, st_ = ctt*X + stt*Yy;  /* its angle in the target frame */
        double cs = sts*X - cts*Yy, ss = cts*X + sts*Yy;   /* and in the source frame */
        double cm[4] = {1, ct, 2*ct*ct-1, 4*ct*ct*ct-3*ct}, sm[4] = {0, st_, 2*st_*ct, st_*(4*ct*ct-1)};
        for (int m = 0; m < NG; m++) {
          #define GG(s) ((1-f)*GT[NG*(s)+m] + f*GT[NG*(s)+m+4*NG])
          int mm_ = GM[m]; double *o = t + NG*3*w;
          o[m] = GG(0)*cm[mm_];                           /* charge */
          o[NG+m] = GG(3)*cm[mm_];                        /* p_z */
          /* source dipole along its own x: component along the pair cs, across it -ss */
          o[2*NG+m] = GG(1)*cs*cm[mm_] - GG(2)*(-ss)*sm[mm_];
        } } }
    memset(s, 0, sizeof(double)*n); memset(so, 0, sizeof(double)*n);
    for (int b = 0; b < p->sub; b++) {
      double h = p->h; double *ks[4] = {k1, k2, k3, k4}, al[4] = {0, h/2, h/2, h}, wt[4] = {1/6., 1/3., 1/3., 1/6.};
      for (int r = 0; r < 4; r++) {
        if (r) { for (int u = 0; u < nl*n; u++) Qt[u] = Q[u] + al[r]*ks[r-1][u]; } else memcpy(Qt, Q, sizeof(double)*nl*n);
        rates(p, M, Qt, A, np, pi, pj, nn, near, gt, wp, ks[r], Om, own, Y, g);
        for (int i = 0; i < n; i++) { s[i] += wt[r]*Om[i]/p->sub; so[i] += wt[r]*own[i]/p->sub; } }
      for (int u = 0; u < nl*n; u++) Q[u] += h/6*(k1[u] + 2*k2[u] + 2*k3[u] + k4[u]);
    }
    /* magnetic field, moments, trap force, spin axis */
    memset(U, 0, sizeof(double)*2*n);
    for (int i = 0; i < n; i++) {
      double x = pos[2*i], y = pos[2*i+1], bx = 0, by = 0, B = 0; mm[3*i+2] = 0; F[2*i] = F[2*i+1] = 0;
      if (p->kind == 0) { bx = p->Bx; by = p->By; B = hypot(bx, by); }
      else if (p->kind == 1) { bx = p->Gr*x; by = p->Gr*y; B = hypot(bx, by); F[2*i] = -p->ktrap*x; F[2*i+1] = -p->ktrap*y; }
      else { double b = p->B0 - p->G*x; F[2*i] = -p->ms*p->kfk*b/(p->ms+p->kfk*b)*p->G;   /* 2 z, 3 across, 4 along */
        if (p->kind == 2) mm[3*i+2] = p->ms*p->kfk*b/(p->ms+p->kfk*b); else { B = b; if (p->kind == 3) by = b; else bx = b; } }
      double m = p->ms*p->kfk*B/(p->ms + p->kfk*B);
      mm[3*i] = B > 0 ? m*bx/B : 0; mm[3*i+1] = B > 0 ? m*by/B : 0;
      if (B > 0) { double ph = atan2(by, bx), G = p->alpha*m*B/p->zeta_z, d = psi[i]-ph; d -= M_PI*floor(d/M_PI + 0.5);
        psi[i] = ph + atan(tan(d)*exp(-G*p->dt)) + (psi[i]-ph-d); }
      if (p->wall > 0) { F[2*i] += p->kc*(fmax(a-x, 0) - fmax(x-(p->wall-a), 0)); }
    }
    for (int i = 0; i < n; i++) { cp[i] = cos(psi[i]); sp[i] = sin(psi[i]); }
    for (int k = 0; k < np; k++) {
      int i = pi[k], j = pj[k]; double *G = geo + 4*k, dx = G[0], dy = G[1], r = G[2]; int c = (int)G[3]; double f = G[3]-c; const double *T = tab + NF*c;
      double fx = 0, fy = 0;
      if (r < 2*a) { fx += p->kc*(2*a-r)*dx; fy += p->kc*(2*a-r)*dy; }
      if (r < 8*a) {                                        /* magnetic dipoles */
        double *mi = mm+3*i, *mj = mm+3*j, ir = mi[0]*dx+mi[1]*dy, jr = mj[0]*dx+mj[1]*dy, ij = mi[0]*mj[0]+mi[1]*mj[1]+mi[2]*mj[2];
        double rr = fmax(r, 2*a), pr = 3e-7/(rr*rr*rr*rr);
        fx += pr*(ir*mj[0] + jr*mi[0] + (ij - 5*ir*jr)*dx); fy += pr*(ir*mj[1] + jr*mi[1] + (ij - 5*ir*jr)*dy); }
      if (p->on && p->fspin > 0) { double w = .5*(s[i]*s[i]+s[j]*s[j])/(p->roll*p->roll)*p->fspin*pow(2*a/fmax(r, 2*a), 4); fx += w*dx; fy += w*dy; }
      if (p->fel > 0 && r < RNEAR*a) {                          /* electric force from the actual charges */
        double *Ai = A+3*i, *Aj = A+3*j;                    /* charge, p_z, p_x (already as physical multipoles / 4 pi eps) */
        double tix = sp[i], tiy = -cp[i], tjx = sp[j], tjy = -cp[j];
        double il = tix*dx+tiy*dy, jl = tjx*dx+tjy*dy, it = -tix*dy+tiy*dx, jt = -tjx*dy+tjy*dx;
        double ci = Ai[0], cj = Aj[0], zi = Ai[1], zj = Aj[1], xi = Ai[2], xj = Aj[2];
        /* W = cc f0 + (c z + z c) f1 + zz f2 + (c_j x_i il - c_i x_j jl) f3 + (z_j x_i il - z_i x_j jl) f4 - x_i x_j (il jl f5 + it jt f6) */
        double f3 = TT(7), f4 = TT(8), f5 = TT(9), f6 = TT(10), d0 = TT(4), d1 = TT(5), d2 = TT(6);
        double d3 = f5, d4 = TT(11), d5 = TT(12), d6 = TT(13), rr = fmax(r/a, 2.0);
        double L3 = cj*xi*il - ci*xj*jl, L4 = zj*xi*il - zi*xj*jl;
        double dW = ci*cj*d0 + (ci*zj+zi*cj)*d1 + zi*zj*d2 + L3*d3 + L4*d4 - xi*xj*(il*jl*d5 + it*jt*d6);
        double dT = (cj*xi*it - ci*xj*jt)*f3 + (zj*xi*it - zi*xj*jt)*f4 - xi*xj*(it*jl + il*jt)*(f5 - f6);
        /* rotating the pair direction by dtheta changes il by +it, it by -il */
        double fr = -p->fel*dW, ft = -p->fel*dT/rr;
        fx += fr*dx - ft*dy; fy += fr*dy + ft*dx; }
      F[2*i] += fx; F[2*i+1] += fy; F[2*j] -= fx; F[2*j+1] -= fy;
      if (p->cadv > 0 && p->on) {                           /* flow carries neighbours along */
        double A_ = TT(2), B_ = TT(3), q = p->cadv*p->frdrag*a;
        double wj = so[j]*q, wi = so[i]*q, tjx = sp[j], tjy = -cp[j], tix = sp[i], tiy = -cp[i];
        double lj = tjx*dx+tjy*dy, li = tix*dx+tiy*dy;
        U[2*i] += wj*(A_*lj*dx + B_*(tjx-lj*dx)); U[2*i+1] += wj*(A_*lj*dy + B_*(tjy-lj*dy));
        U[2*j] += wi*(A_*li*dx + B_*(tix-li*dx)); U[2*j+1] += wi*(A_*li*dy + B_*(tiy-li*dy)); }
    }
    for (int i = 0; i < n; i++) {
      double v = p->on ? p->V0*s[i]/p->roll : 0;            /* U is a*Omega in model time units; tfac folded into cadv */
      pos[2*i]   += p->dt*( v*sin(psi[i]) + U[2*i]   + F[2*i]/p->gamma_t);
      pos[2*i+1] += p->dt*(-v*cos(psi[i]) + U[2*i+1] + F[2*i+1]/p->gamma_t);
      if (p->Lx > 0) pos[2*i] -= p->Lx*floor(pos[2*i]/p->Lx);
      if (p->Ly > 0) pos[2*i+1] -= p->Ly*floor(pos[2*i+1]/p->Ly);
      meanS[i] += s[i]/p->roll/steps; absS[i] += fabs(s[i]/p->roll)/steps;
      if (!(fabs(pos[2*i]) < 1) || !(fabs(s[i]) < 1e6)) bad = 1; }
    if (sumF && st == steps-1) memcpy(sumF, F, sizeof(double)*2*n);
  }
  free(near); free(cp); free(sp); free(pi); free(pj); free(wp); free(gt); free(geo); free(k1); free(Qt); free(Y); free(g); free(Om); free(own); free(s); free(so); free(F); free(U); free(mm);
  return bad;
}
