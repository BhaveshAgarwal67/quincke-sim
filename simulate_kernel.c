/* Fast stepping for simulate.py. SI units. See simulate.py for what each rule means. */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

typedef struct {
    double a, gam, kc, dt;            /* radius, drag, contact spring, step */
    double V, D, w, omega, t_sw;      /* speed, random motion, twitching share, frequency, switching time */
    double ms, kfk, gpsi;             /* magnetisation curve; anisotropy / spin drag about vertical */
    double B0, G, ktrap, Gr;          /* field at the wall and gradient; trap force and field slopes */
    double Lx, Ly, W;                 /* periodic lengths (0 = open), distance between walls (0 = none) */
    double r_al, k_al, noise, g_all;  /* crowd rule: range, rate, share of random choices, pull of the whole crowd's swirl */
    int n, kind, n_crowd, on;         /* kind 0 uniform x, 1 trap, 2 pile Bz, 3 pile across, 4 pile along */
} Par;

static inline uint64_t nxt(uint64_t *s) {
    uint64_t x = s[0], y = s[1]; s[0] = y; x ^= x << 23; s[1] = x ^ y ^ (x >> 17) ^ (y >> 26); return s[1] + y;
}
static inline double uni(uint64_t *s) { return (nxt(s) >> 11) * (1.0 / 9007199254740992.0); }
static inline void gauss2(uint64_t *s, double *g) {
    double u, v, q; do { u = 2 * uni(s) - 1; v = 2 * uni(s) - 1; q = u * u + v * v; } while (q >= 1 || q == 0);
    q = sqrt(-2 * log(q) / q); g[0] = u * q; g[1] = v * q;
}
static inline double wrap(double d, double L) { return L > 0 ? d - L * rint(d / L) : d; }

static int build(const Par *p, const double *x, double rc, int *nb, int *st, int cap) {
    int m = 0;                                            /* half list: j > i */
    for (int i = 0; i < p->n; i++) {
        st[i] = m;
        for (int j = i + 1; j < p->n; j++) {
            double dx = wrap(x[2*i] - x[2*j], p->Lx); if (dx > rc || dx < -rc) continue;
            double dy = wrap(x[2*i+1] - x[2*j+1], p->Ly);
            if (dx*dx + dy*dy < rc*rc) { if (m == cap) return -1; nb[m++] = j; }
        }
    }
    st[p->n] = m; return 0;
}

/* frep: each bead's repulsion at contact [N]; vfac: speed factor. Returns 0, or -1 on failure. */
int advance(const Par *p, long steps, double *x, double *psi, double *sg, int *osc, double *ph,
            const double *frep, const double *vfac, uint64_t *rng) {
    int n = p->n, cap = n * 200, fail = 0;
    double d0 = 2 * p->a, rc = 4 * d0, skin = 0.8 * d0, dt = p->dt, kick = sqrt(2 * p->D * dt);
    int *nb = malloc(cap * sizeof(int)), *st = malloc((n + 1) * sizeof(int));
    double *x0 = malloc(2*n*sizeof(double)), *F = malloc(2*n*sizeof(double)), *m = malloc(2*n*sizeof(double)), *mz = malloc(n*sizeof(double));
    double *H = malloc(2*n*sizeof(double)); int *cnt = malloc(n*sizeof(int));
    int every = (int)fmax(1, rint(1e-3 / dt)), fresh = 1;
    for (long k = 0; k < steps && !fail; k++) {
        double big = 0;
        if (!fresh) for (int i = 0; i < n; i++) {
            double dx = wrap(x[2*i]-x0[2*i], p->Lx), dy = wrap(x[2*i+1]-x0[2*i+1], p->Ly), q = dx*dx + dy*dy; if (q > big) big = q;
        }
        if (!(big < 1)) { fail = 1; break; }
        if (fresh || big > skin*skin/4) { if (build(p, x, rc + skin, nb, st, cap)) { fail = 1; break; } memcpy(x0, x, 2*n*sizeof(double)); fresh = 0; }
        for (int i = 0; i < n; i++) {                     /* field, moment, outside force, spin axis */
            double X = x[2*i], Y = x[2*i+1], Bx = 0, By = 0, Bz = 0, fx = 0, fy = 0;
            if (p->kind == 0) Bx = p->B0;
            else if (p->kind == 1) { Bx = p->Gr*X; By = p->Gr*Y; fx = -p->ktrap*X; fy = -p->ktrap*Y; }
            else { double b = fmax(p->B0 - p->G*X, 0); if (p->kind == 2) Bz = b; else if (p->kind == 3) By = b; else Bx = b;
                   fx = -p->G * p->ms*p->kfk*b/(p->ms + p->kfk*b); }
            double B = sqrt(Bx*Bx + By*By + Bz*Bz), c = p->ms*p->kfk/(p->ms + p->kfk*B);
            m[2*i] = c*Bx; m[2*i+1] = c*By; mz[i] = c*Bz;
            double Bp = sqrt(Bx*Bx + By*By);
            if (Bp > 0) {
                double phi = atan2(By, Bx), e = psi[i] - phi; e -= M_PI*rint(e/M_PI);
                psi[i] += atan(tan(e)*exp(-p->gpsi*c*Bp*Bp*dt)) - e;
            }
            if (p->W > 0) { if (X < p->a) fx += p->kc*(p->a - X); if (X > p->W - p->a) fx -= p->kc*(X - p->W + p->a); }
            F[2*i] = fx; F[2*i+1] = fy;
        }
        for (int i = 0; i < n; i++) for (int q = st[i]; q < st[i+1]; q++) {
            int j = nb[q];
            double dx = wrap(x[2*i]-x[2*j], p->Lx), dy = wrap(x[2*i+1]-x[2*j+1], p->Ly), r2 = dx*dx + dy*dy;
            if (r2 > rc*rc) continue;
            double r = sqrt(r2) + 1e-15, ux = dx/r, uy = dy/r, h = fmax(r, d0), h4 = 1/(h*h*h*h), fr = 0;
            if (r < d0) fr += p->kc*(d0 - r);
            if (p->on) fr += 0.5*(frep[i]+frep[j]) * d0*d0*d0*d0*h4;
            double mi = m[2*i]*ux + m[2*i+1]*uy, mj = m[2*j]*ux + m[2*j+1]*uy, mm = m[2*i]*m[2*j] + m[2*i+1]*m[2*j+1] + mz[i]*mz[j];
            double c = 3e-7*h4, fx = c*(mi*m[2*j] + mj*m[2*i] + (mm - 5*mi*mj)*ux) + fr*ux,
                   fy = c*(mi*m[2*j+1] + mj*m[2*i+1] + (mm - 5*mi*mj)*uy) + fr*uy;
            F[2*i] += fx; F[2*i+1] += fy; F[2*j] -= fx; F[2*j+1] -= fy;
        }
        if (p->on && k % every == 0) {
            double T = every*dt;
            memset(H, 0, 2*n*sizeof(double)); memset(cnt, 0, n*sizeof(int));
            for (int i = 0; i < n; i++) for (int q = st[i]; q < st[i+1]; q++) {
                int j = nb[q]; double dx = wrap(x[2*i]-x[2*j], p->Lx), dy = wrap(x[2*i+1]-x[2*j+1], p->Ly);
                if (dx*dx + dy*dy > p->r_al*p->r_al) continue;
                cnt[i]++; cnt[j]++;
                H[2*i] += sg[j]*sin(psi[j]); H[2*i+1] -= sg[j]*cos(psi[j]); H[2*j] += sg[i]*sin(psi[i]); H[2*j+1] -= sg[i]*cos(psi[i]);
            }
            double M = 0;                                        /* net swirl of the crowd, -1 to 1 (trap only) */
            if (p->kind == 1) { for (int i = 0; i < n; i++) M -= sg[i]*(x[2*i]*cos(psi[i]) + x[2*i+1]*sin(psi[i]))/(hypot(x[2*i], x[2*i+1]) + 1e-15); M /= n; }
            for (int i = 0; i < n; i++) {
                if (p->k_al > 0 && cnt[i] >= p->n_crowd) {       /* crowd rule */
                    osc[i] = 0;
                    if (uni(rng) < p->k_al*T)
                        sg[i] = uni(rng) < p->noise ? (uni(rng) < 0.5 ? 1 : -1) : ((H[2*i]*sin(psi[i]) - H[2*i+1]*cos(psi[i]))/cnt[i]
                                 - p->g_all*M*(x[2*i]*cos(psi[i]) + x[2*i+1]*sin(psi[i]))/(hypot(x[2*i], x[2*i+1]) + 1e-15) >= 0 ? 1 : -1);
                } else if (p->w >= 1) osc[i] = 1;
                else if (osc[i]) { if (uni(rng) < T/p->t_sw) { osc[i] = 0; sg[i] = uni(rng) < 0.5 ? 1 : -1; } }
                else if (uni(rng) < T/p->t_sw * p->w/(1 - p->w)) { osc[i] = 1; ph[i] = sg[i] > 0 ? 0 : M_PI; }
            }
        }
        for (int i = 0; i < n; i++) {
            double vx = F[2*i]/p->gam, vy = F[2*i+1]/p->gam, g[2];
            if (p->on) {
                ph[i] += p->omega*vfac[i]*dt;
                double v = p->V*vfac[i]*(osc[i] ? cos(ph[i]) : sg[i]);
                vx += v*sin(psi[i]); vy -= v*cos(psi[i]);
            }
            x[2*i] += vx*dt; x[2*i+1] += vy*dt;
            if (p->on && kick > 0) { gauss2(rng, g); x[2*i] += kick*g[0]; x[2*i+1] += kick*g[1]; }
            if (!isfinite(x[2*i]) || !isfinite(x[2*i+1])) fail = 1;
        }
    }
    for (int i = 0; i < n; i++) { if (p->Lx > 0) x[2*i] -= p->Lx*floor(x[2*i]/p->Lx); if (p->Ly > 0) x[2*i+1] -= p->Ly*floor(x[2*i+1]/p->Ly); }
    free(nb); free(st); free(x0); free(F); free(m); free(mz); free(H); free(cnt);
    return fail ? -1 : 0;
}
