// pse kernels: per-station batched LPSE march, LST start (shift-invert
// Arnoldi + Schur Ritz pairs + bordered Newton), far-field eigensolves,
// banded LU.  One CUDA thread block per mode; the same code runs with one
// thread per block on the host (OpenMP over modes).
#include "pse/core.hpp"
#include <cstdlib>
#include <cstring>
#include <cstdio>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#endif

using namespace pse;
namespace {
HD inline cd csqrtz(cd z) { return csqrt(z); }
}

// --------------------------------------------------------------- context
enum { KK_GAM = 0, KK_A, KK_AX, KK_AY, KK_AZ, KK_B, KK_BX, KK_BY, KK_BZ,
       KK_C, KK_CX, KK_CY, KK_CZ, KK_EQ, KK_EX, KK_EY, KK_EZ, NKEYS_K };

struct Ctx {
    // sizes
    int ny, nv, n, m, nb, S, Bmax, na, far_mode, kc, ke, iu, iv, iw;
    int nonparallel, mixed, kryl_m;
    // station data (device or host pointers)
    double *J, *Jy, *Jx, *d1, *d2, *Pn, *Bw, *qref, *w, *w2, *Tmap, *col,
        *dpdq, *rho;
    int* active;
    // per-mode work
    size_t wsize;      // complex entries per mode
    size_t isize;      // ints per mode
    size_t dsize;      // doubles per mode
    cd* work;
    int* iwork;
    double* dwork;
};

struct Work {
    cd *G, *G1, *G2, *LU, *T1, *T2, *DL, *v0, *v1, *v2, *v3, *v4, *v5, *kry,
        *small, *fz;
    int *piv, *pivL, *ism;
    double *rrow, *dsm;
};

HD inline Work work_of(const Ctx& c, int b) {
    Work W;
    cd* p = c.work + (size_t)b * c.wsize;
    size_t gsz = (size_t)c.ny * 9 * c.nv * c.nv;
    size_t ss = (size_t)c.S * c.S;
    W.G = p; p += gsz;
    W.G1 = p; p += gsz;
    W.G2 = p; p += gsz;
    W.LU = p; p += (size_t)c.nb * 2 * ss;
    W.T1 = p; p += (size_t)c.nb * ss;
    W.T2 = p; p += (size_t)c.nb * ss;
    W.DL = p; p += 6 * ss + c.S * 4;             // 2S x 3S working rows
    W.v0 = p; p += 2 * c.n;
    W.v1 = p; p += 2 * c.n;
    W.v2 = p; p += 2 * c.n;
    W.v3 = p; p += 2 * c.n;
    W.v4 = p; p += 2 * c.n;
    W.v5 = p; p += 2 * c.n;
    W.kry = p; p += (size_t)(c.kryl_m + 1) * 2 * c.n;
    W.small = p; p += 8 * 72 * 72;
    W.fz = p; p += 4 * c.nv * c.nv;
    int* q = c.iwork + (size_t)b * c.isize;
    W.piv = q; q += (size_t)c.nb * c.S;
    W.pivL = q; q += c.S;
    W.ism = q; q += 4 * 72;
    double* d = c.dwork + (size_t)b * c.dsize;
    W.rrow = d; d += c.n;
    W.dsm = d; d += 4 * 72;
    return W;
}

HD inline size_t ctx_wsize(int ny, int nv, int nb, int S, int n, int km) {
    size_t gsz = (size_t)ny * 9 * nv * nv, ss = (size_t)S * S;
    return 3 * gsz + (size_t)nb * 4 * ss + 6 * ss + 4 * S + 12 * (size_t)n +
           (size_t)(km + 1) * 2 * n + 8 * 72 * 72 + 4 * (size_t)nv * nv;
}

// ---------------------------------------------------------- coefficients
// Jacobian element
HD inline double Jv(const double* J, int key, int j, int a, int c, int ny, int nv) {
    return J[(((size_t)key * ny + j) * nv + a) * nv + c];
}

struct Coef {
    cd L0, L1, L2, M0, M1;
};

// pse.operators.StationOperators.coefficients for one (node, row, col)
HD inline Coef coef(const Ctx& c, int j, int a, int k, cd al, double be,
                    double by, double bx, double om, cd dadx, int nonpar,
                    int with_y_beta) {
    const int ny = c.ny, nv = c.nv;
#define JJ(K) Jv(c.J, K, j, a, k, ny, nv)
#define JY(K) Jv(c.Jy, K, j, a, k, ny, nv)
#define JX(K) Jv(c.Jx, K, j, a, k, ny, nv)
    cd ia = C(-al.i, al.r);            // i alpha
    cd ib = C(0.0, be);
    cd F0 = C(JJ(KK_A)) + ia * JJ(KK_AX) + ib * JJ(KK_AZ);
    cd G0 = C(JJ(KK_B)) + ia * JJ(KK_BX) + ib * JJ(KK_BZ);
    cd H0 = C(JJ(KK_C)) + ia * JJ(KK_CX) + ib * JJ(KK_CZ);
    cd E0 = C(JJ(KK_EQ)) + ia * JJ(KK_EX) + ib * JJ(KK_EZ);
    double byy = with_y_beta ? by : 0.0;
    cd dG0 = C(JY(KK_B)) + ia * JY(KK_BX) + C(0.0, byy * JJ(KK_BZ) + be * JY(KK_BZ));
    Coef r;
    r.L0 = C(0.0, -om) * JJ(KK_GAM) + ia * F0 + dG0 + ib * H0 + E0;
    r.L1 = ia * JJ(KK_AY) + G0 + C(JY(KK_BY)) + ib * JJ(KK_CY) + C(JJ(KK_EY));
    r.L2 = C(JJ(KK_BY));
    r.M0 = ia * JJ(KK_AX) + F0 + C(JY(KK_BX)) + ib * JJ(KK_CX) + C(JJ(KK_EX));
    r.M1 = c.mixed ? C(JJ(KK_AY) + JJ(KK_BX)) : C(0.0);
    if (nonpar) {
        cd idadx = C(-dadx.i, dadx.r);
        r.L0 += C(JX(KK_A)) + ia * JX(KK_AX) + idadx * JJ(KK_AX) +
                C(0.0, bx * JJ(KK_AZ) + be * JX(KK_AZ));
        r.L1 += C(JX(KK_AY));
        r.M0 += C(JX(KK_AX));
    }
#undef JJ
#undef JY
#undef JX
    return r;
}

// ------------------------------------------------------- small dense LA
// (single thread; A row major n x n)
HD int lu_small(cd* A, int n, int* piv) {
    for (int j = 0; j < n; ++j) {
        int p = j;
        double best = cabsv(A[j * n + j]);
        for (int r = j + 1; r < n; ++r) {
            double v = cabsv(A[r * n + j]);
            if (v > best) { best = v; p = r; }
        }
        piv[j] = p;
        if (best == 0.0) return 1;
        if (p != j)
            for (int k = 0; k < n; ++k) { cd t = A[j * n + k]; A[j * n + k] = A[p * n + k]; A[p * n + k] = t; }
        for (int r = j + 1; r < n; ++r) {
            cd l = A[r * n + j] / A[j * n + j];
            A[r * n + j] = l;
            for (int k = j + 1; k < n; ++k) A[r * n + k] -= l * A[j * n + k];
        }
    }
    return 0;
}
HD void lus_small(const cd* A, int n, const int* piv, cd* x) {
    for (int j = 0; j < n; ++j) if (piv[j] != j) { cd t = x[j]; x[j] = x[piv[j]]; x[piv[j]] = t; }
    for (int r = 1; r < n; ++r) for (int k = 0; k < r; ++k) x[r] -= A[r * n + k] * x[k];
    for (int r = n - 1; r >= 0; --r) {
        for (int k = r + 1; k < n; ++k) x[r] -= A[r * n + k] * x[k];
        x[r] = x[r] / A[r * n + r];
    }
}

// Complex Schur decomposition A = Q T Q^H (Hessenberg + shifted QR), then
// right eigenvectors V (columns) by triangular back substitution.  n <= 72.
// A is overwritten by T.  Q, V: n x n.  w: eigenvalues.  Returns 0 on success.
HD int schur_eig(cd* A, int n, cd* Q, cd* V, cd* w, cd* tmp) {
    for (int r = 0; r < n; ++r) for (int k = 0; k < n; ++k) Q[r * n + k] = C(r == k ? 1.0 : 0.0);
    // Householder reduction to Hessenberg
    for (int k = 0; k < n - 2; ++k) {
        double alpha2 = 0.0;
        for (int r = k + 1; r < n; ++r) alpha2 += cabs2(A[r * n + k]);
        double nrm = sqrt(alpha2);
        if (nrm == 0.0) continue;
        cd x0 = A[(k + 1) * n + k];
        double ax0 = cabsv(x0);
        cd ph = ax0 > 0 ? x0 / ax0 : C(1.0);
        // v = x + ph*nrm e1
        for (int r = k + 1; r < n; ++r) tmp[r] = A[r * n + k];
        tmp[k + 1] = tmp[k + 1] + ph * nrm;
        double vn = 0.0;
        for (int r = k + 1; r < n; ++r) vn += cabs2(tmp[r]);
        if (vn == 0.0) continue;
        // A = (I - 2 v v^H / vn) A (I - 2 v v^H / vn)
        for (int col = 0; col < n; ++col) {
            cd s = C(0.0);
            for (int r = k + 1; r < n; ++r) s += conjg(tmp[r]) * A[r * n + col];
            s = s * (2.0 / vn);
            for (int r = k + 1; r < n; ++r) A[r * n + col] -= tmp[r] * s;
        }
        for (int row = 0; row < n; ++row) {
            cd s = C(0.0);
            for (int r = k + 1; r < n; ++r) s += A[row * n + r] * tmp[r];
            s = s * (2.0 / vn);
            for (int r = k + 1; r < n; ++r) A[row * n + r] -= s * conjg(tmp[r]);
        }
        for (int row = 0; row < n; ++row) {
            cd s = C(0.0);
            for (int r = k + 1; r < n; ++r) s += Q[row * n + r] * tmp[r];
            s = s * (2.0 / vn);
            for (int r = k + 1; r < n; ++r) Q[row * n + r] -= s * conjg(tmp[r]);
        }
        for (int r = k + 2; r < n; ++r) A[r * n + k] = C(0.0);
    }
    // shifted QR
    int hi = n - 1, iter = 0, tot = 0;
    const double eps = 2.220446049250313e-16;
    while (hi >= 0) {
        if (hi == 0) { w[0] = A[0]; break; }
        int l = hi;
        while (l > 0) {
            double s = cabsv(A[(l - 1) * n + l - 1]) + cabsv(A[l * n + l]);
            if (s == 0.0) s = 1.0;
            if (cabsv(A[l * n + l - 1]) <= eps * s) { A[l * n + l - 1] = C(0.0); break; }
            --l;
        }
        if (l == hi) { w[hi] = A[hi * n + hi]; --hi; iter = 0; continue; }
        if (++tot > 60 * n) return 1;
        ++iter;
        cd a = A[(hi - 1) * n + hi - 1], bq = A[(hi - 1) * n + hi],
           cq = A[hi * n + hi - 1], d = A[hi * n + hi];
        cd mu;
        if (iter % 11 == 10) {
            mu = d + C(0.75 * cabsv(A[hi * n + hi - 1]), 0.3 * cabsv(A[hi * n + hi - 1]));
        } else {
            cd tr = 0.5 * (a + d);
            cd disc = csqrtz(0.25 * (a - d) * (a - d) + bq * cq);
            cd m1 = tr + disc, m2 = tr - disc;
            mu = cabsv(m1 - d) < cabsv(m2 - d) ? m1 : m2;
        }
        for (int k = l; k <= hi; ++k) A[k * n + k] -= mu;
        cd* cs = tmp;          // rotations: c real in .r, s complex
        cd* sn = tmp + n;
        for (int k = l; k < hi; ++k) {
            cd f = A[k * n + k], g = A[(k + 1) * n + k];
            double af = cabsv(f), ag = cabsv(g), rr = hypot(af, ag);
            double cc;
            cd s;
            if (rr == 0.0) { cc = 1.0; s = C(0.0); }
            else if (af == 0.0) { cc = 0.0; s = conjg(g) / ag; }
            else { cc = af / rr; s = (f / af) * conjg(g) / rr; }
            cs[k] = C(cc);
            sn[k] = s;
            for (int j = k; j < n; ++j) {
                cd x = A[k * n + j], y = A[(k + 1) * n + j];
                A[k * n + j] = cc * x + s * y;
                A[(k + 1) * n + j] = -(conjg(s) * x) + cc * y;
            }
        }
        for (int k = l; k < hi; ++k) {
            double cc = cs[k].r;
            cd s = sn[k];
            int top = k + 2 < hi ? k + 2 : hi;
            for (int i = 0; i <= top; ++i) {
                cd x = A[i * n + k], y = A[i * n + k + 1];
                A[i * n + k] = cc * x + conjg(s) * y;
                A[i * n + k + 1] = -(s * x) + cc * y;
            }
            for (int i = 0; i < n; ++i) {
                cd x = Q[i * n + k], y = Q[i * n + k + 1];
                Q[i * n + k] = cc * x + conjg(s) * y;
                Q[i * n + k + 1] = -(s * x) + cc * y;
            }
        }
        for (int k = l; k <= hi; ++k) A[k * n + k] += mu;
    }
    // eigenvectors of T, then V = Q Y
    double tn = 0.0;
    for (int r = 0; r < n; ++r) for (int k = r; k < n; ++k) tn = fmax(tn, cabsv(A[r * n + k]));
    double small = eps * fmax(tn, 1e-300);
    for (int k = 0; k < n; ++k) {
        cd* y = tmp;
        for (int r = 0; r < n; ++r) y[r] = C(0.0);
        y[k] = C(1.0);
        for (int r = k - 1; r >= 0; --r) {
            cd s = C(0.0);
            for (int q = r + 1; q <= k; ++q) s += A[r * n + q] * y[q];
            cd den = A[r * n + r] - A[k * n + k];
            if (cabsv(den) < small) den = C(small);
            y[r] = -(s / den);
        }
        double nr = 0.0;
        for (int r = 0; r < n; ++r) {
            cd s = C(0.0);
            for (int q = 0; q <= k; ++q) s += Q[r * n + q] * y[q];
            V[r * n + k] = s;
            nr += cabs2(s);
        }
        nr = sqrt(nr);
        for (int r = 0; r < n; ++r) V[r * n + k] = V[r * n + k] / nr;
    }
    return 0;
}

// --------------------------------------------- far-field Riccati rows
// pse.bcs.farfield_rows on the reduced pencil (R0 + lam R1 + lam^2 R2),
// m = na.  Output C0 (m x m) with C0 q + C1 dq/dy = 0, C1 = I unless the
// fallback (C0 = I, C1 = 0) is taken; returns 1 for the fallback.
HD int farfield_rows_small(cd* R0, cd* R1, cd* R2, int m, const double* col,
                           cd* C0, cd* sm, int* ism) {
    // equilibrate
    for (int r = 0; r < m; ++r) {
        double rn = 0.0;
        for (int k = 0; k < m; ++k) {
            R0[r * m + k] = R0[r * m + k] * col[k];
            R1[r * m + k] = R1[r * m + k] * col[k];
            R2[r * m + k] = R2[r * m + k] * col[k];
            rn = fmax(rn, fmax(cabsv(R0[r * m + k]), fmax(cabsv(R1[r * m + k]), cabsv(R2[r * m + k]))));
        }
        if (rn == 0.0) rn = 1.0;
        for (int k = 0; k < m; ++k) {
            R0[r * m + k] = R0[r * m + k] / rn;
            R1[r * m + k] = R1[r * m + k] / rn;
            R2[r * m + k] = R2[r * m + k] / rn;
        }
    }
    double s1 = 0.0, s2 = 0.0;
    for (int k = 0; k < m * m; ++k) { s1 = fmax(s1, cabsv(R1[k])); s2 = fmax(s2, cabsv(R2[k])); }
    double sl = (s1 > 0 && s2 > 0) ? s1 / s2 : 1.0;
    const int N = 2 * m;
    // P = [[S0, S1 sl],[0, I]],  Q = [[0, -S2 sl^2],[I, 0]]
    cd* P = sm;
    cd* Qm = sm + N * N;
    cd* K = sm + 2 * N * N;
    cd* Qs = sm + 3 * N * N;
    cd* V = sm + 4 * N * N;
    cd* wv = sm + 5 * N * N;
    cd* tmp = wv + N;
    for (int k = 0; k < N * N; ++k) { P[k] = C(0.0); Qm[k] = C(0.0); }
    for (int r = 0; r < m; ++r)
        for (int k = 0; k < m; ++k) {
            P[r * N + k] = R0[r * m + k];
            P[r * N + m + k] = R1[r * m + k] * sl;
            Qm[r * N + m + k] = -(R2[r * m + k] * (sl * sl));
        }
    for (int r = 0; r < m; ++r) { P[(m + r) * N + m + r] = C(1.0); Qm[(m + r) * N + r] = C(1.0); }
    // K = (P - s0 Q)^-1 Q, eigenvalues th -> lam = s0 + 1/th
    const cd s0 = C(0.4231, 0.1873);
    for (int k = 0; k < N * N; ++k) K[k] = P[k] - s0 * Qm[k];
    if (lu_small(K, N, ism)) return 1;
    // columns of Q solved
    cd* X = Qs;
    for (int col_ = 0; col_ < N; ++col_) {
        for (int r = 0; r < N; ++r) tmp[r] = Qm[r * N + col_];
        lus_small(K, N, ism, tmp);
        for (int r = 0; r < N; ++r) X[r * N + col_] = tmp[r];
    }
    cd* Qsch = K;   // reuse
    if (schur_eig(X, N, Qsch, V, wv, tmp)) return 1;
    // finite eigenvalues
    double thmax = 0.0;
    for (int k = 0; k < N; ++k) thmax = fmax(thmax, cabsv(wv[k]));
    int nf = 0;
    cd* lam = tmp;               // reuse after schur
    int* idx = ism;
    for (int k = 0; k < N; ++k) {
        if (cabsv(wv[k]) <= 1e-13 * thmax) continue;
        cd l = s0 + C(1.0) / wv[k];
        lam[nf] = l * sl;
        idx[nf] = k;
        ++nf;
    }
    if (nf < m) return 1;
    // select the m most negative real parts (stable selection sort)
    int* sel = ism + N;
    int* used = ism + 2 * N;
    for (int k = 0; k < nf; ++k) used[k] = 0;
    for (int t = 0; t < m; ++t) {
        int best = -1;
        for (int k = 0; k < nf; ++k)
            if (!used[k] && (best < 0 || lam[k].r < lam[best].r)) best = k;
        used[best] = 1;
        sel[t] = best;
    }
    // Vd (m x m) = top half of the selected eigenvectors, unscaled by col
    cd* Vd = P;
    cd* Lm = Qm;
    for (int t = 0; t < m; ++t) {
        int k = idx[sel[t]];
        for (int r = 0; r < m; ++r) Vd[r * m + t] = V[r * N + k] * col[r];
        Lm[t] = lam[sel[t]];
    }
    // cond_1(Vd) and inverse
    double n1 = 0.0;
    for (int k = 0; k < m; ++k) {
        double s = 0.0;
        for (int r = 0; r < m; ++r) s += cabsv(Vd[r * m + k]);
        n1 = fmax(n1, s);
    }
    cd* LUv = Qs;
    for (int k = 0; k < m * m; ++k) LUv[k] = Vd[k];
    int* pv = ism + 3 * N;
    if (lu_small(LUv, m, pv)) return 1;
    cd* Vi = V;      // m x m inverse
    for (int k = 0; k < m; ++k) {
        for (int r = 0; r < m; ++r) wv[r] = C(r == k ? 1.0 : 0.0);
        lus_small(LUv, m, pv, wv);
        for (int r = 0; r < m; ++r) Vi[r * m + k] = wv[r];
    }
    double ni = 0.0;
    for (int k = 0; k < m; ++k) {
        double s = 0.0;
        for (int r = 0; r < m; ++r) s += cabsv(Vi[r * m + k]);
        ni = fmax(ni, s);
    }
    if (n1 * ni > 1e12 * sqrt((double)m)) return 1;
    // C0 = -Vd diag(lam) Vd^-1
    for (int r = 0; r < m; ++r)
        for (int k = 0; k < m; ++k) {
            cd s = C(0.0);
            for (int t = 0; t < m; ++t) s += Vd[r * m + t] * Lm[t] * Vi[t * m + k];
            C0[r * m + k] = -s;
        }
    return 0;
}

// ------------------------------------------------------ operator assembly
struct KMode {
    cd alpha;          // operator alpha
    cd far_alpha;      // alpha for the far-field rows
    double omega;
    const double *beta, *by, *bx;
    cd dadx;
    double cbl;        // BDF coefficient of q_i (march), 0 for LST
    double sst;        // stabilisation s
    int nonpar, with_M;
    int m0 = 0;        // m = 0 NPSE mode: drop dp/dx from M (row u)
    int neumann = 0;   // mean-flow distortion: Neumann far rows
};

// G = P (L + cbl (M + s L)) + Bw + far rows;  G2 = P (M + s L) if with_M.
// Far rows (active variables of the last node) are rebuilt from the
// asymptotic condition at far_alpha when far_mode == 1.
DEV void assemble(const Ctx& c, Blk& b, const KMode& md, cd* G, cd* G2,
                 cd* scratch, int* iscr, int* far_fail) {
    const int ny = c.ny, nv = c.nv, nn = nv * nv;
    const size_t tot = (size_t)ny * 9 * nn;
    // T = L + cbl (M + s L) and Mt = M + s L into G and G2 (unprojected)
    for (size_t e = b.tid; e < (size_t)ny * nn; e += b.nt) {
        int j = (int)(e / nn), a = (int)((e / nv) % nv), k = (int)(e % nv);
        Coef q = coef(c, j, a, k, md.alpha, md.beta[j], md.by[j], md.bx[j],
                      md.omega, md.dadx, md.nonpar, 1);
        if (md.m0 && a == c.iu) q.M0 -= C(c.dpdq[j * nv + k]);
        for (int o = 0; o < 9; ++o) {
            double d1 = c.d1[j * 9 + o], d2 = c.d2[j * 9 + o];
            cd L = d1 * q.L1 + d2 * q.L2;
            cd M = d1 * q.M1;
            if (o == 4) { L += q.L0; M += q.M0; }
            cd Mt = M + md.sst * L;
            size_t ix = ((size_t)(j * 9 + o) * nv + a) * nv + k;
            G[ix] = L + md.cbl * Mt;
            if (md.with_M) G2[ix] = Mt;
        }
    }
    SYNC();
    // apply the node-local projector P row-wise:  X <- P_j X, in place per
    // (j, o, column) with a column buffer of nv entries per thread task
    for (size_t e = b.tid; e < (size_t)ny * 9 * nv; e += b.nt) {
        int j = (int)(e / (9 * nv)), o = (int)((e / nv) % 9), k = (int)(e % nv);
        cd colv[32];
        cd colm[32];
        for (int a = 0; a < nv; ++a) {
            colv[a] = G[((size_t)(j * 9 + o) * nv + a) * nv + k];
            if (md.with_M) colm[a] = G2[((size_t)(j * 9 + o) * nv + a) * nv + k];
        }
        for (int a = 0; a < nv; ++a) {
            cd s = C(0.0), sm = C(0.0);
            for (int r = 0; r < nv; ++r) {
                double p = c.Pn[((size_t)j * nv + a) * nv + r];
                if (p != 0.0) { s += p * colv[r]; if (md.with_M) sm += p * colm[r]; }
            }
            size_t ix = ((size_t)(j * 9 + o) * nv + a) * nv + k;
            G[ix] = s + C(c.Bw[ix]);
            if (md.with_M) G2[ix] = sm;
        }
    }
    SYNC();
    (void)tot;
    if (md.neumann) {
        const int jl = ny - 1;
        for (int e = b.tid; e < c.na * 9 * nv; e += b.nt) {
            int kk = e / (9 * nv), o = (e / nv) % 9, v = e % nv, ar = c.active[kk];
            double d1 = c.d1[jl * 9 + o];
            G[((size_t)(jl * 9 + o) * nv + ar) * nv + v] = C(v == ar ? d1 : 0.0);
        }
        SYNC();
        return;
    }
    if (c.far_mode != 1) return;
    // asymptotic far-field rows at the last node (thread 0)
    if (b.tid == 0) {
        const int na = c.na, jl = ny - 1;
        cd* L0f = scratch;
        cd* L1f = L0f + nn;
        cd* L2f = L1f + nn;
        cd* R0 = L2f + nn;
        cd* R1 = R0 + na * nv;
        cd* R2 = R1 + na * nv;
        cd* C0 = R2 + na * nv;
        cd* sm = C0 + na * na;
        double bl = md.beta[jl];
        for (int a = 0; a < nv; ++a)
            for (int k = 0; k < nv; ++k) {
                Coef q = coef(c, jl, a, k, md.far_alpha, bl, 0.0, 0.0, md.omega,
                              C(0.0), 0, 0);
                L0f[a * nv + k] = q.L0;
                L1f[a * nv + k] = q.L1;
                L2f[a * nv + k] = q.L2;
            }
        for (int r = 0; r < na; ++r)
            for (int k = 0; k < na; ++k) {
                cd s0 = C(0.0), s1 = C(0.0), s2 = C(0.0);
                int ar = c.active[r];
                for (int v = 0; v < nv; ++v) {
                    double t = c.Tmap[v * na + k];
                    if (t == 0.0) continue;
                    s0 += L0f[ar * nv + v] * t;
                    s1 += L1f[ar * nv + v] * t;
                    s2 += L2f[ar * nv + v] * t;
                }
                R0[r * na + k] = s0;
                R1[r * na + k] = s1;
                R2[r * na + k] = s2;
            }
        double colr[32];
        for (int k = 0; k < na; ++k) colr[k] = c.col[c.active[k]];
        int fb = farfield_rows_small(R0, R1, R2, na, colr, C0, sm, iscr);
        if (far_fail) *far_fail = fb;
        for (int kk = 0; kk < na; ++kk) {
            int ar = c.active[kk];
            for (int o = 0; o < 9; ++o)
                for (int v = 0; v < nv; ++v)
                    G[((size_t)(jl * 9 + o) * nv + ar) * nv + v] = C(c.Bw[((size_t)(jl * 9 + o) * nv + ar) * nv + v]);
            for (int vv = 0; vv < na; ++vv) {
                int av = c.active[vv];
                cd c0 = fb ? C(kk == vv ? 1.0 : 0.0) : C0[kk * na + vv];
                double c1 = fb ? 0.0 : (kk == vv ? 1.0 : 0.0);
                G[((size_t)(jl * 9 + 4) * nv + ar) * nv + av] += c0;
                if (c1 != 0.0)
                    for (int o = 0; o < 9; ++o) {
                        double d1 = c.d1[jl * 9 + o];
                        if (d1 != 0.0) G[((size_t)(jl * 9 + o) * nv + ar) * nv + av] += C(c1 * d1);
                    }
            }
        }
    }
    SYNC();
}

// y = G x  (node-offset blocks)
DEV void band_mv(const Ctx& c, Blk& b, const cd* G, const cd* x, cd* y) {
    const int ny = c.ny, nv = c.nv;
    for (int e = b.tid; e < ny * nv; e += b.nt) {
        int j = e / nv, a = e % nv;
        cd s = C(0.0);
        for (int o = 0; o < 9; ++o) {
            int kn = j + o - 4;
            if (kn < 0 || kn >= ny) continue;
            const cd* g = G + ((size_t)(j * 9 + o) * nv + a) * nv;
            const cd* xx = x + (size_t)kn * nv;
            for (int k = 0; k < nv; ++k) s += g[k] * xx[k];
        }
        y[e] = s;
    }
    SYNC();
}

// ----------------------------------------------- block-banded LU solver
// super-block (K, K2) element (rr, cc) of the scaled operator r G c
HD inline cd sb(const Ctx& c, const cd* G, const double* rrow, int K, int K2,
                int rr, int cc) {
    const int nv = c.nv, m = c.m;
    int p = rr / nv, a = rr % nv, q = cc / nv, bcol = cc % nv;
    int j = K * m + p, k = K2 * m + q;
    if (j >= c.ny || k >= c.ny) return C((j == k && a == bcol) ? 1.0 : 0.0);
    int o = k - j + 4;
    if (o < 0 || o > 8) return C(0.0);
    return G[((size_t)(j * 9 + o) * nv + a) * nv + bcol] * (rrow[j * nv + a] * c.qref[bcol]);
}

// Factor: banded LU with partial pivoting over 2S x S panels.
DEV int band_factor(const Ctx& c, Blk& b, const cd* G, const double* rrow, Work& W) {
    const int S = c.S, nb = c.nb, S2 = 2 * S, S3 = 3 * S;
    cd* Wp = W.DL;                // working rows: 2S x 3S
    // working top row (block row 0): [D0, U0, 0]
    for (int e = b.tid; e < S * S3; e += b.nt) {
        int r = e / S3, cc = e % S3;
        int K2 = cc / S;
        Wp[e] = (K2 <= 1 && K2 < nb) ? sb(c, G, rrow, 0, K2, r, cc % S) : C(0.0);
    }
    SYNC();
    int fail = 0;
    for (int k = 0; k < nb - 1; ++k) {
        // bottom rows: block row k+1 at columns k, k+1, k+2
        for (int e = b.tid; e < S * S3; e += b.nt) {
            int r = e / S3, cc = e % S3;
            int K2 = k + cc / S;
            Wp[(size_t)S * S3 + e] = (K2 < nb) ? sb(c, G, rrow, k + 1, K2, r, cc % S) : C(0.0);
        }
        SYNC();
        for (int j = 0; j < S; ++j) {
            double best = -1.0;
            int bi = S2;
            for (int r = j + b.tid; r < S2; r += b.nt) {
                double v = cabsv(Wp[(size_t)r * S3 + j]);
                if (v > best || (v == best && r < bi)) { best = v; bi = r; }
            }
            int p = blk_argmax(b, best, bi);
            if (b.tid == 0) W.piv[(size_t)k * S + j] = p;
            if (p != j)
                for (int cc = b.tid; cc < S3; cc += b.nt) {
                    cd t = Wp[(size_t)j * S3 + cc];
                    Wp[(size_t)j * S3 + cc] = Wp[(size_t)p * S3 + cc];
                    Wp[(size_t)p * S3 + cc] = t;
                }
            SYNC();
            cd piv = Wp[(size_t)j * S3 + j];
            if (cabsv(piv) == 0.0) fail = 1;
            for (int r = j + 1 + b.tid; r < S2; r += b.nt)
                Wp[(size_t)r * S3 + j] = Wp[(size_t)r * S3 + j] / piv;
            SYNC();
            int wd = S3 - j - 1, rows = S2 - j - 1;
            for (int e = b.tid; e < rows * wd; e += b.nt) {
                int r = j + 1 + e / wd, cc = j + 1 + e % wd;
                Wp[(size_t)r * S3 + cc] -= Wp[(size_t)r * S3 + j] * Wp[(size_t)j * S3 + cc];
            }
            SYNC();
        }
        // store panel (2S x S), T1, T2 (top S rows), next working row
        cd* LUk = W.LU + (size_t)k * S2 * S;
        cd* T1k = W.T1 + (size_t)k * S * S;
        cd* T2k = W.T2 + (size_t)k * S * S;
        for (int e = b.tid; e < S2 * S; e += b.nt) LUk[e] = Wp[(size_t)(e / S) * S3 + e % S];
        for (int e = b.tid; e < S * S; e += b.nt) {
            int r = e / S, cc = e % S;
            T1k[e] = Wp[(size_t)r * S3 + S + cc];
            T2k[e] = Wp[(size_t)r * S3 + 2 * S + cc];
        }
        SYNC();
        for (int e = b.tid; e < S * S3; e += b.nt) {
            int r = e / S3, cc = e % S3;
            Wp[e] = cc < 2 * S ? Wp[(size_t)(S + r) * S3 + S + cc] : C(0.0);
        }
        SYNC();
    }
    // last diagonal block: LU with pivoting (S x S) stored in LU[nb-1]
    cd* Ll = W.LU + (size_t)(nb - 1) * S2 * S;
    for (int e = b.tid; e < S * S; e += b.nt) Ll[e] = Wp[(size_t)(e / S) * S3 + e % S];
    SYNC();
    for (int j = 0; j < S; ++j) {
        double best = -1.0;
        int bi = S;
        for (int r = j + b.tid; r < S; r += b.nt) {
            double v = cabsv(Ll[(size_t)r * S + j]);
            if (v > best || (v == best && r < bi)) { best = v; bi = r; }
        }
        int p = blk_argmax(b, best, bi);
        if (b.tid == 0) W.pivL[j] = p;
        if (p != j)
            for (int cc = b.tid; cc < S; cc += b.nt) {
                cd t = Ll[(size_t)j * S + cc];
                Ll[(size_t)j * S + cc] = Ll[(size_t)p * S + cc];
                Ll[(size_t)p * S + cc] = t;
            }
        SYNC();
        cd piv = Ll[(size_t)j * S + j];
        if (cabsv(piv) == 0.0) fail = 1;
        for (int r = j + 1 + b.tid; r < S; r += b.nt) Ll[(size_t)r * S + j] = Ll[(size_t)r * S + j] / piv;
        SYNC();
        int wd = S - j - 1;
        for (int e = b.tid; e < wd * wd; e += b.nt) {
            int r = j + 1 + e / wd, cc = j + 1 + e % wd;
            Ll[(size_t)r * S + cc] -= Ll[(size_t)r * S + j] * Ll[(size_t)j * S + cc];
        }
        SYNC();
    }
    return fail;
}

// upper-triangular solve with S x S block U (row stride ld), in place
DEV void utri(Blk& b, const cd* U, int S, int ld, cd* x) {
    for (int j = S - 1; j >= 0; --j) {
        cd xj = x[j] / U[(size_t)j * ld + j];
        SYNC();
        if (b.tid == 0) x[j] = xj;
        for (int r = b.tid; r < j; r += b.nt) x[r] -= U[(size_t)r * ld + j] * xj;
        SYNC();
    }
}

// solve (r G c) z = rhs  (rhs, z: length nb*S; rhs overwritten)
DEV void band_solve(const Ctx& c, Blk& b, Work& W, cd* rhs) {
    const int S = c.S, nb = c.nb, S2 = 2 * S;
    cd* buf = W.v5;                               // 2S scratch (n >= S guaranteed)
    for (int k = 0; k < nb - 1; ++k) {
        for (int e = b.tid; e < S2; e += b.nt) buf[e] = rhs[(size_t)k * S + e];
        SYNC();
        const cd* LUk = W.LU + (size_t)k * S2 * S;
        // all row interchanges first (rows were swapped whole during the
        // factorisation, so L is stored in the final row order), then
        // forward substitution with the unit lower trapezoid
        if (b.tid == 0)
            for (int j = 0; j < S; ++j) {
                int p = W.piv[(size_t)k * S + j];
                if (p != j) { cd t = buf[j]; buf[j] = buf[p]; buf[p] = t; }
            }
        SYNC();
        for (int j = 0; j < S; ++j) {
            cd bj = buf[j];
            for (int r = j + 1 + b.tid; r < S2; r += b.nt) buf[r] -= LUk[(size_t)r * S + j] * bj;
            SYNC();
        }
        for (int e = b.tid; e < S2; e += b.nt) rhs[(size_t)k * S + e] = buf[e];
        SYNC();
    }
    // last block
    cd* x = rhs + (size_t)(nb - 1) * S;
    const cd* Ll = W.LU + (size_t)(nb - 1) * S2 * S;
    if (b.tid == 0)
        for (int j = 0; j < S; ++j) {
            int p = W.pivL[j];
            if (p != j) { cd t = x[j]; x[j] = x[p]; x[p] = t; }
        }
    SYNC();
    for (int j = 0; j < S; ++j) {
        cd xj = x[j];
        for (int r = j + 1 + b.tid; r < S; r += b.nt) x[r] -= Ll[(size_t)r * S + j] * xj;
        SYNC();
    }
    utri(b, Ll, S, S, x);
    // back substitution
    for (int k = nb - 2; k >= 0; --k) {
        cd* xk = rhs + (size_t)k * S;
        const cd* T1k = W.T1 + (size_t)k * S * S;
        const cd* T2k = W.T2 + (size_t)k * S * S;
        const cd* x1 = rhs + (size_t)(k + 1) * S;
        const cd* x2 = (k + 2 < nb) ? rhs + (size_t)(k + 2) * S : nullptr;
        for (int r = b.tid; r < S; r += b.nt) {
            cd s = C(0.0);
            for (int q = 0; q < S; ++q) s += T1k[(size_t)r * S + q] * x1[q];
            if (x2) for (int q = 0; q < S; ++q) s += T2k[(size_t)r * S + q] * x2[q];
            buf[r] = xk[r] - s;
        }
        SYNC();
        for (int r = b.tid; r < S; r += b.nt) xk[r] = buf[r];
        SYNC();
        utri(b, W.LU + (size_t)k * S2 * S, S, S, xk);
    }
}

// row scaling r = 1 / max_row |G c|
DEV void row_scale(const Ctx& c, Blk& b, const cd* G, double* rrow) {
    const int ny = c.ny, nv = c.nv;
    for (int e = b.tid; e < ny * nv; e += b.nt) {
        int j = e / nv, a = e % nv;
        double mx = 0.0;
        for (int o = 0; o < 9; ++o)
            for (int k = 0; k < nv; ++k)
                mx = fmax(mx, cabsv(G[((size_t)(j * 9 + o) * nv + a) * nv + k]) * c.qref[k]);
        rrow[e] = mx == 0.0 ? 1.0 : 1.0 / mx;
    }
    SYNC();
}

// solve G x = y for physical x (scaled internally); y length n, x length n
DEV int scaled_solve(const Ctx& c, Blk& b, Work& W, const cd* y, cd* x, cd* buf) {
    const int n = c.n, nv = c.nv, tot = c.nb * c.S;
    for (int e = b.tid; e < tot; e += b.nt) buf[e] = e < n ? y[e] * W.rrow[e] : C(0.0);
    SYNC();
    band_solve(c, b, W, buf);
    for (int e = b.tid; e < n; e += b.nt) x[e] = buf[e] * c.qref[e % nv];
    SYNC();
    return 0;
}

// weighted inner product  sum conj(a) b w_j w2_v
DEV cd winner(const Ctx& c, Blk& b, const cd* a, const cd* x) {
    cd s = C(0.0);
    for (int e = b.tid; e < c.n; e += b.nt)
        s += conjg(a[e]) * x[e] * (c.w[e / c.nv] * c.w2[e % c.nv]);
    return blk_sum(b, s);
}

// mode diagnostics: energy, far fraction, p_wall, n_pmin
DEV void diagnostics(const Ctx& c, Blk& b, const cd* v, double* out, double* dbuf) {
    const int ny = c.ny, nv = c.nv;
    double e_tot = 0.0, e_far = 0.0, ke = 0.0;
    for (int j = b.tid; j < ny; j += b.nt) {
        double E = 0.0;
        for (int a = 0; a < nv; ++a) E += cabs2(v[j * nv + a] / c.qref[a]);
        e_tot += E * c.w[j];
        if (j >= c.kc) e_far += E * c.w[j];
        double k2 = cabs2(v[j * nv + c.iu]) + cabs2(v[j * nv + c.iv]) + cabs2(v[j * nv + c.iw]);
        ke += c.rho[j] * k2 * c.w[j];
        cd ph = C(0.0);
        for (int a = 0; a < nv; ++a) ph += c.dpdq[j * nv + a] * v[j * nv + a];
        dbuf[j] = cabsv(ph);
    }
    cd s1 = blk_sum(b, C(e_tot, e_far));
    cd s2 = blk_sum(b, C(ke, 0.0));
    double pm = 0.0;
    for (int j = b.tid; j < ny; j += b.nt) pm = fmax(pm, dbuf[j]);
    pm = blk_max(b, pm);
    if (b.tid == 0) {
        out[0] = sqrt(fabs(s2.r));
        out[1] = s1.i / fmax(s1.r, 1e-300);
        double den = fmax(pm, 1e-300);
        out[2] = dbuf[0] / den;
        int top = c.ke > 2 ? c.ke : 2, cnt = 0;
        for (int j = 1; j < top && j + 1 < ny; ++j)
            if (dbuf[j] / den < dbuf[j - 1] / den && dbuf[j] / den <= dbuf[j + 1] / den) ++cnt;
        out[3] = cnt;
    }
    SYNC();
}

// ======================================================= per-mode drivers
struct MarchIn {
    const double *omega, *beta, *by, *bx, *s_stab;
    const cd *alpha0, *ha, *past, *qstart;
    double cbl, dx, tol;
    int alpha_iter;
};
struct MarchOut {
    cd *alpha, *q;
    double* diag;
    int *iters, *flags;
};

DEV void march_mode(const Ctx& c, int bm, Blk& b, const MarchIn& in, const MarchOut& out) {
    Work W = work_of(c, bm);
    const int n = c.n, ny = c.ny;
    KMode md;
    md.omega = in.omega[bm];
    md.beta = in.beta + (size_t)bm * ny;
    md.by = in.by + (size_t)bm * ny;
    md.bx = in.bx + (size_t)bm * ny;
    md.cbl = in.cbl;
    md.sst = in.s_stab[bm];
    md.nonpar = c.nonparallel;
    md.with_M = 1;
    const cd* past = in.past + (size_t)bm * n;
    cd a = in.alpha0[bm];
    cd ha = in.ha[bm];
    cd* qn = W.v0;
    cd* rhs = W.v1;
    cd* sol = W.v2;
    for (int e = b.tid; e < n; e += b.nt) qn[e] = in.qstart[(size_t)bm * n + e];
    SYNC();
    int it, ff = 0, flags = 0;
    for (it = 0; it < in.alpha_iter; ++it) {
        md.alpha = a;
        md.far_alpha = a;
        md.dadx = (a - ha) / in.dx;
        assemble(c, b, md, W.G, W.G1, W.small, W.ism, &ff);
        if (ff) flags |= 2;
        band_mv(c, b, W.G1, past, rhs);
        for (int e = b.tid; e < n; e += b.nt) rhs[e] = -rhs[e];
        SYNC();
        if (it == 0) row_scale(c, b, W.G, W.rrow);
        if (band_factor(c, b, W.G, W.rrow, W)) flags |= 1;
        scaled_solve(c, b, W, rhs, sol, W.v3);
        // dq/dx = cbl q + past
        for (int e = b.tid; e < n; e += b.nt) W.v4[e] = in.cbl * sol[e] + past[e];
        SYNC();
        cd num = winner(c, b, sol, W.v4);
        cd den = winner(c, b, sol, sol);
        cd da = C(0.0, -1.0) * num / den;
        a = a + da;
        for (int e = b.tid; e < n; e += b.nt) qn[e] = sol[e];
        SYNC();
        if (cabsv(da) < in.tol * fmax(cabsv(a), 1.0)) { ++it; break; }
    }
    for (int e = b.tid; e < n; e += b.nt) out.q[(size_t)bm * n + e] = qn[e];
    double dg[4];
    diagnostics(c, b, qn, b.tid == 0 ? out.diag + 4 * bm : dg, W.dsm);
    if (b.tid == 0) {
        out.alpha[bm] = a;
        out.iters[bm] = it;
        out.flags[bm] = flags;
    }
    SYNC();
}

// ------------------------------------------------- forced solve (NPSE)
struct SolveIn {
    const double *omega, *beta, *by, *bx, *s_stab;
    const cd *alpha, *dadx, *past, *forcing;
    const int *m0, *neumann;
    double cbl;
};
DEV void solve_mode(const Ctx& c, int bm, Blk& b, const SolveIn& in, cd* qout, int* flags) {
    Work W = work_of(c, bm);
    const int n = c.n, ny = c.ny, nv = c.nv;
    KMode md;
    md.omega = in.omega[bm];
    md.beta = in.beta + (size_t)bm * ny;
    md.by = in.by + (size_t)bm * ny;
    md.bx = in.bx + (size_t)bm * ny;
    md.cbl = in.cbl;
    md.sst = in.s_stab[bm];
    md.nonpar = c.nonparallel;
    md.with_M = 1;
    md.alpha = in.alpha[bm];
    md.far_alpha = md.alpha;
    md.dadx = in.dadx[bm];
    md.m0 = in.m0[bm];
    md.neumann = in.neumann[bm];
    int ff = 0, fl = 0;
    assemble(c, b, md, W.G, W.G1, W.small, W.ism, &ff);
    if (ff) fl |= 2;
    const cd* past = in.past + (size_t)bm * n;
    const cd* fo = in.forcing + (size_t)bm * n;
    cd* rhs = W.v1;
    band_mv(c, b, W.G1, past, rhs);
    for (int e = b.tid; e < n; e += b.nt) {
        int j = e / nv, a = e % nv;
        cd s = C(0.0);
        for (int r = 0; r < nv; ++r) {
            double p = c.Pn[((size_t)j * nv + a) * nv + r];
            if (p != 0.0) s += p * fo[j * nv + r];
        }
        rhs[e] = -(rhs[e] + s);
    }
    SYNC();
    row_scale(c, b, W.G, W.rrow);
    if (band_factor(c, b, W.G, W.rrow, W)) fl |= 1;
    scaled_solve(c, b, W, rhs, W.v2, W.v3);
    for (int e = b.tid; e < n; e += b.nt) qout[(size_t)bm * n + e] = W.v2[e];
    if (b.tid == 0) flags[bm] = fl;
    SYNC();
}

// ---------------------------------------------------------- LST start
struct LstIn {
    const double *omega, *beta, *by;
    const cd* sigma;
    const cd* qguess;        // non-null: Newton from (sigma, qguess) only
    int k, m, newton_it;
    double c_lo, c_hi, ff_max, pwall_min, u_e, newton_tol, d_rel;
};
struct LstOut {
    cd *alpha, *q;
    double* diag;    // [found, converged, res, far_fraction, p_wall, n_pmin, c_phase, energy]
};

// companion shift-invert operator:  x = (P - s Q)^-1 Q v, v = [v1; v2]
// x1 = A(s)^-1 ( -A2 (v2 + s v1) - A1 v1 ),  x2 = v1 + s x1
DEV void lst_op(const Ctx& c, Blk& b, Work& W, cd s, const cd* v, cd* x) {
    const int n = c.n;
    const cd* v1 = v;
    const cd* v2 = v + n;
    cd* t = W.v3;
    cd* y = W.v4;
    for (int e = b.tid; e < n; e += b.nt) t[e] = v2[e] + s * v1[e];
    SYNC();
    band_mv(c, b, W.G2, t, y);         // A2 t
    band_mv(c, b, W.G1, v1, t);        // A1 v1
    for (int e = b.tid; e < n; e += b.nt) y[e] = -(y[e] + t[e]);
    SYNC();
    scaled_solve(c, b, W, y, x, W.v3);      // v3 free here; v5 is band_solve's
    for (int e = b.tid; e < n; e += b.nt) x[n + e] = v1[e] + s * x[e];
    SYNC();
}

// assemble the parallel operator at alpha (far rows at far_alpha) into G
DEV void assemble_lst(const Ctx& c, Blk& b, Work& W, cd alpha, cd far_alpha,
                     double om, const double* be, const double* by, int* ff) {
    KMode md;
    md.alpha = alpha;
    md.far_alpha = far_alpha;
    md.omega = om;
    md.beta = be;
    md.by = by;
    md.bx = be;           // unused (parallel)
    md.dadx = C(0.0);
    md.cbl = 0.0;
    md.sst = 0.0;
    md.nonpar = 0;
    md.with_M = 0;
    assemble(c, b, md, W.G, nullptr, W.small, W.ism, ff);
}

DEV void lst_mode(const Ctx& c, int bm, Blk& b, const LstIn& in, const LstOut& out) {
    Work W = work_of(c, bm);
    const int n = c.n, ny = c.ny, nv = c.nv, nn = nv * nv;
    const double om = in.omega[bm];
    const double* be = in.beta + (size_t)bm * ny;
    const double* by = in.by + (size_t)bm * ny;
    const cd sg = in.sigma[bm];
    double* od = out.diag + 8 * bm;
    int ff = 0;
    cd best_a = C(0.0);
    cd* xbest = W.v1;
    int have = 0;
    if (in.qguess) {
        for (int e = b.tid; e < n; e += b.nt) xbest[e] = in.qguess[(size_t)bm * n + e];
        SYNC();
        best_a = sg;
        have = 1;
        goto newton;
    }
    {
    // A(s) with far rows frozen at s, and the projected A1, A2 (far rows 0)
    assemble_lst(c, b, W, sg, sg, om, be, by, &ff);
    for (int e = b.tid; e < ny * nn; e += b.nt) {
        int j = e / nn, a = (e / nv) % nv, k = e % nv;
        // polynomial coefficients of the parallel operator
        Coef q0 = coef(c, j, a, k, C(0.0), be[j], by[j], 0.0, om, C(0.0), 0, 1);
        Coef qp = coef(c, j, a, k, C(1.0), be[j], by[j], 0.0, om, C(0.0), 0, 1);
        Coef qm = coef(c, j, a, k, C(-1.0), be[j], by[j], 0.0, om, C(0.0), 0, 1);
        cd A1d = 0.5 * (qp.L0 - qm.L0), A2d = 0.5 * (qp.L0 + qm.L0) - q0.L0;
        cd A1o = 0.5 * (qp.L1 - qm.L1);
        for (int o = 0; o < 9; ++o) {
            size_t ix = ((size_t)(j * 9 + o) * nv + a) * nv + k;
            double d1 = c.d1[j * 9 + o];
            W.G1[ix] = d1 * A1o + (o == 4 ? A1d : C(0.0));
            W.G2[ix] = o == 4 ? A2d : C(0.0);
        }
    }
    SYNC();
    for (size_t e = b.tid; e < (size_t)ny * 9 * nv; e += b.nt) {
        int j = (int)(e / (9 * nv)), o = (int)((e / nv) % 9), k = (int)(e % nv);
        cd c1[32], c2[32];
        for (int a = 0; a < nv; ++a) {
            c1[a] = W.G1[((size_t)(j * 9 + o) * nv + a) * nv + k];
            c2[a] = W.G2[((size_t)(j * 9 + o) * nv + a) * nv + k];
        }
        for (int a = 0; a < nv; ++a) {
            cd s1 = C(0.0), s2 = C(0.0);
            for (int r = 0; r < nv; ++r) {
                double p = c.Pn[((size_t)j * nv + a) * nv + r];
                if (p != 0.0) { s1 += p * c1[r]; s2 += p * c2[r]; }
            }
            W.G1[((size_t)(j * 9 + o) * nv + a) * nv + k] = s1;
            W.G2[((size_t)(j * 9 + o) * nv + a) * nv + k] = s2;
        }
    }
    SYNC();
    row_scale(c, b, W.G, W.rrow);
    band_factor(c, b, W.G, W.rrow, W);
    // Arnoldi on the shift-invert companion operator
    const int m = in.m, N2 = 2 * n;
    cd* Vk = W.kry;
    cd* H = W.small;                       // (m+1) x m, ld m
    for (int e = b.tid; e < (m + 1) * m; e += b.nt) H[e] = C(0.0);
    for (int e = b.tid; e < N2; e += b.nt) {
        unsigned s = 2654435761u * (unsigned)(e + 1) + 12345u;
        s ^= s >> 13; s *= 0x5bd1e995u; s ^= s >> 15;
        Vk[e] = C((double)(s & 0xffff) / 65536.0 - 0.5, 0.0);
    }
    SYNC();
    {
        cd nr = C(0.0);
        for (int e = b.tid; e < N2; e += b.nt) nr += C(cabs2(Vk[e]));
        nr = blk_sum(b, nr);
        double inv = 1.0 / sqrt(nr.r);
        for (int e = b.tid; e < N2; e += b.nt) Vk[e] = Vk[e] * inv;
        SYNC();
    }
    int mm = m;
    for (int jk = 0; jk < m; ++jk) {
        cd* vj = Vk + (size_t)jk * N2;
        cd* w = Vk + (size_t)(jk + 1) * N2;
        // Arnoldi in equilibrated variables (similarity D^-1 Op D,
        // D = diag(q_ref)): same spectrum, far better conditioned basis
        for (int e = b.tid; e < N2; e += b.nt) W.v0[e] = vj[e] * c.qref[(e % n) % nv];
        SYNC();
        lst_op(c, b, W, sg, W.v0, w);
        for (int e = b.tid; e < N2; e += b.nt) w[e] = w[e] / c.qref[(e % n) % nv];
        SYNC();
        for (int pass = 0; pass < 2; ++pass)
            for (int i = 0; i <= jk; ++i) {
                cd* vi = Vk + (size_t)i * N2;
                cd s = C(0.0);
                for (int e = b.tid; e < N2; e += b.nt) s += conjg(vi[e]) * w[e];
                s = blk_sum(b, s);
                for (int e = b.tid; e < N2; e += b.nt) w[e] -= s * vi[e];
                SYNC();
                if (b.tid == 0) H[i * m + jk] += s;
                SYNC();
            }
        cd nr = C(0.0);
        for (int e = b.tid; e < N2; e += b.nt) nr += C(cabs2(w[e]));
        nr = blk_sum(b, nr);
        double h = sqrt(nr.r);
        if (b.tid == 0 && jk + 1 < m) H[(jk + 1) * m + jk] = C(h);
        SYNC();
        if (h < 1e-300) { mm = jk + 1; break; }
        for (int e = b.tid; e < N2; e += b.nt) w[e] = w[e] * (1.0 / h);
        SYNC();
    }
    // Ritz pairs (thread 0), candidates sorted by |theta|
    cd* Hs = W.small + (size_t)(m + 1) * m;
    cd* Qs = Hs + (size_t)m * m;
    cd* Ys = Qs + (size_t)m * m;
    cd* th = Ys + (size_t)m * m;
    cd* tmp = th + m;
    int* order = W.ism;
    int ok = 1;
    if (b.tid == 0) {
        for (int r = 0; r < mm; ++r) for (int k = 0; k < mm; ++k) Hs[r * mm + k] = H[r * m + k];
        ok = schur_eig(Hs, mm, Qs, Ys, th, tmp) == 0;
        for (int k = 0; k < mm; ++k) order[k] = k;
        for (int i = 1; i < mm; ++i) {       // insertion sort by -|theta|
            int key = order[i], j = i - 1;
            while (j >= 0 && cabsv(th[order[j]]) < cabsv(th[key])) { order[j + 1] = order[j]; --j; }
            order[j + 1] = key;
        }
        od[0] = ok ? 1.0 : 0.0;
    }
    SYNC();
    ok = od[0] > 0.5;
    // evaluate candidates: alpha = s + 1/theta, Ritz vector x1 = V_m y (top)
    int kk = in.k < mm ? in.k : mm;
    double best_score = 1e300;
    cd* xr = W.v2;
    for (int t = 0; ok && t < kk; ++t) {
        int idx = order[t];
        cd thv = th[idx];
        if (cabsv(thv) == 0.0) continue;
        cd al = sg + C(1.0) / thv;
        if (!(al.r > 0.0)) continue;
        double cph = om / al.r / in.u_e;
        if (cph < in.c_lo || cph > in.c_hi) continue;
        for (int e = b.tid; e < n; e += b.nt) {
            cd s = C(0.0);
            for (int q = 0; q < mm; ++q) s += Vk[(size_t)q * N2 + e] * Ys[q * mm + idx];
            xr[e] = s * c.qref[e % nv];
        }
        SYNC();
        double dg[4];
        diagnostics(c, b, xr, dg, W.dsm);
        // broadcast thread 0 result
        if (b.tid == 0) { od[3] = dg[1]; od[4] = dg[2]; }
        SYNC();
        if (od[3] > in.ff_max || od[4] < in.pwall_min) continue;
        double score = al.i / fabs(al.r);
        if (score < best_score) {
            best_score = score;
            best_a = al;
            for (int e = b.tid; e < n; e += b.nt) xbest[e] = xr[e];
            SYNC();
            have = 1;
        }
    }
    }
newton:
    if (!have) {
        if (b.tid == 0) od[0] = 0.0;
        SYNC();
        return;
    }
    // bordered Newton with the alpha-dependent far rows (scaled space)
    cd a = best_a;
    cd* q = W.v0;          // scaled vector
    cd* cv = W.v1;         // conj(q0)
    assemble_lst(c, b, W, a, a, om, be, by, &ff);
    row_scale(c, b, W.G, W.rrow);         // Scaling.calibrate at alpha0
    {
        cd nr = C(0.0);
        for (int e = b.tid; e < n; e += b.nt) {
            q[e] = xbest[e] / c.qref[e % nv];
            nr += C(cabs2(q[e]));
        }
        nr = blk_sum(b, nr);
        double inv = 1.0 / sqrt(nr.r);
        for (int e = b.tid; e < n; e += b.nt) { q[e] = q[e] * inv; cv[e] = conjg(q[e]); }
        SYNC();
    }
    cd* r1 = W.v2;
    cd* y1 = W.v3;
    cd* y2 = W.v4;
    cd* tq = W.kry;            // Krylov basis no longer needed
    cd* tq2 = W.kry + n;
    cd* rb = W.kry + 2 * n;
    double da_abs = 1e300, res = 0.0;
    int its = 0;
    const int tot = c.nb * c.S;
    for (int it = 0; it < in.newton_it; ++it) {
        ++its;
        double h = in.d_rel * fmax(cabsv(a), 1.0);
        // dA q via A(a+h) q - A(a) q  (scaled: r A (c q))
        for (int e = b.tid; e < n; e += b.nt) tq[e] = q[e] * c.qref[e % nv];
        SYNC();
        assemble_lst(c, b, W, a + C(h), a + C(h), om, be, by, &ff);
        band_mv(c, b, W.G, tq, y2);
        assemble_lst(c, b, W, a, a, om, be, by, &ff);
        band_mv(c, b, W.G, tq, r1);
        for (int e = b.tid; e < n; e += b.nt) {
            y2[e] = (y2[e] - r1[e]) * (W.rrow[e] / h);   // dA q (scaled rows)
            r1[e] = r1[e] * W.rrow[e];                   // A q
        }
        SYNC();
        band_factor(c, b, W.G, W.rrow, W);
        // y1 = -A^-1 r1 ; y2 <- A^-1 y2  (scaled operator: band_solve)
        for (int e = b.tid; e < tot; e += b.nt) rb[e] = e < n ? -r1[e] : C(0.0);
        SYNC();
        band_solve(c, b, W, rb);
        for (int e = b.tid; e < n; e += b.nt) y1[e] = rb[e];
        SYNC();
        for (int e = b.tid; e < tot; e += b.nt) rb[e] = e < n ? y2[e] : C(0.0);
        SYNC();
        band_solve(c, b, W, rb);
        for (int e = b.tid; e < n; e += b.nt) tq2[e] = rb[e];
        SYNC();
        cd cy1 = C(0.0), cy2 = C(0.0), cq = C(0.0);
        for (int e = b.tid; e < n; e += b.nt) {
            cy1 += cv[e] * y1[e];
            cy2 += cv[e] * tq2[e];
            cq += cv[e] * q[e];
        }
        cy1 = blk_sum(b, cy1);
        cy2 = blk_sum(b, cy2);
        cq = blk_sum(b, cq);
        cd rc = cq - C(1.0);
        cd da = (cy1 + rc) / cy2;
        for (int e = b.tid; e < n; e += b.nt) q[e] = q[e] + (y1[e] - da * tq2[e]);
        SYNC();
        a = a + da;
        da_abs = cabsv(da);
        if (da_abs < in.newton_tol * fmax(cabsv(a), 1.0) && it >= 1) break;
    }
    // residual and output (physical vector, unit 2-norm in scaled space)
    for (int e = b.tid; e < n; e += b.nt) tq[e] = q[e] * c.qref[e % nv];
    SYNC();
    assemble_lst(c, b, W, a, a, om, be, by, &ff);
    band_mv(c, b, W.G, tq, r1);
    cd rr = C(0.0), qq = C(0.0);
    for (int e = b.tid; e < n; e += b.nt) {
        rr += C(cabs2(r1[e] * W.rrow[e]));
        qq += C(cabs2(q[e]));
    }
    rr = blk_sum(b, rr);
    qq = blk_sum(b, qq);
    res = sqrt(rr.r) / fmax(sqrt(qq.r), 1e-300);
    double qn = sqrt(qq.r);
    for (int e = b.tid; e < n; e += b.nt) out.q[(size_t)bm * n + e] = q[e] * (c.qref[e % nv] / qn);
    SYNC();
    double dg[4];
    diagnostics(c, b, out.q + (size_t)bm * n, b.tid == 0 ? od + 4 : dg, W.dsm);
    if (b.tid == 0) {
        // od[4..7] = energy, far_fraction, p_wall, n_pmin -> reorder
        double en = od[4], fr = od[5], pw = od[6], nm = od[7];
        out.alpha[bm] = a;
        od[0] = 1.0;
        od[1] = (da_abs < 1e-6 * fmax(cabsv(a), 1.0) && res < 1e-6) ? 1.0 : 0.0;
        od[2] = res;
        od[3] = fr;
        od[4] = pw;
        od[5] = nm;
        od[6] = om / a.r / in.u_e;
        od[7] = en;
        (void)its;
    }
    SYNC();
}

// ================================================================ API
#ifdef __CUDACC__
__global__ void k_march(Ctx c, MarchIn in, MarchOut out) {
    __shared__ double sv[NT_MAX];
    __shared__ int si[NT_MAX];
    __shared__ cd sc[NT_MAX];
    Blk b{(int)threadIdx.x, (int)blockDim.x, sv, si, sc};
    march_mode(c, blockIdx.x, b, in, out);
}
__global__ void k_lst(Ctx c, LstIn in, LstOut out) {
    __shared__ double sv[NT_MAX];
    __shared__ int si[NT_MAX];
    __shared__ cd sc[NT_MAX];
    Blk b{(int)threadIdx.x, (int)blockDim.x, sv, si, sc};
    lst_mode(c, blockIdx.x, b, in, out);
}
__global__ void k_solve(Ctx c, SolveIn in, cd* q, int* fl) {
    __shared__ double sv[NT_MAX];
    __shared__ int si[NT_MAX];
    __shared__ cd sc[NT_MAX];
    Blk b{(int)threadIdx.x, (int)blockDim.x, sv, si, sc};
    solve_mode(c, blockIdx.x, b, in, q, fl);
}
static void* dmalloc(size_t n) { void* p = nullptr; if (n) cudaMalloc(&p, n); return p; }
static void dfree(void* p) { if (p) cudaFree(p); }
static void h2d(void* d, const void* h, size_t n) { if (n) cudaMemcpy(d, h, n, cudaMemcpyHostToDevice); }
static void d2h(void* h, const void* d, size_t n) { if (n) cudaMemcpy(h, d, n, cudaMemcpyDeviceToHost); }
#define BACKEND 1
#else
static void* dmalloc(size_t n) { return n ? calloc(n, 1) : nullptr; }
static void dfree(void* p) { free(p); }
static void h2d(void* d, const void* h, size_t n) { if (n) memcpy(d, h, n); }
static void d2h(void* h, const void* d, size_t n) { if (n) memcpy(h, d, n); }
#define BACKEND 0
#endif

struct Handle {
    Ctx c;
    // device copies of per-call inputs/outputs
    double* d_in;
    size_t d_in_sz;
    cd* d_cin;
    size_t d_cin_sz;
    cd* d_cout;
    size_t d_cout_sz;
    double* d_dout;
    size_t d_dout_sz;
    int* d_iout;
    size_t d_iout_sz;
};

template <typename T>
static T* grow(T*& p, size_t& cur, size_t need) {
    if (need > cur) { dfree(p); p = (T*)dmalloc(need * sizeof(T)); cur = need; }
    return p;
}

extern "C" {

int pse_backend() { return BACKEND; }

// bind this process to GPU (local_rank % device count); no-op on the CPU
int pse_set_device(int local_rank) {
#ifdef __CUDACC__
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) return -1;
    cudaSetDevice(local_rank % n);
    return local_rank % n;
#else
    (void)local_rank;
    return 0;
#endif
}

void* pse_create(int Bmax, int ny, int nv, int m_nodes, int kryl_m) {
    Handle* h = (Handle*)calloc(1, sizeof(Handle));
    Ctx& c = h->c;
    c.ny = ny; c.nv = nv; c.n = ny * nv; c.m = m_nodes;
    c.nb = (ny + m_nodes - 1) / m_nodes; c.S = m_nodes * nv; c.Bmax = Bmax;
    c.kryl_m = kryl_m;
    c.wsize = ctx_wsize(ny, nv, c.nb, c.S, c.n, kryl_m);
    c.isize = (size_t)c.nb * c.S + c.S + 4 * 72;
    c.dsize = (size_t)c.n + 4 * 72 + ny;
    c.work = (cd*)dmalloc(sizeof(cd) * c.wsize * Bmax);
    c.iwork = (int*)dmalloc(sizeof(int) * c.isize * Bmax);
    c.dwork = (double*)dmalloc(sizeof(double) * c.dsize * Bmax);
    size_t J = (size_t)NKEYS_K * ny * nv * nv;
    c.J = (double*)dmalloc(8 * J);
    c.Jy = (double*)dmalloc(8 * J);
    c.Jx = (double*)dmalloc(8 * J);
    c.d1 = (double*)dmalloc(8 * ny * 9);
    c.d2 = (double*)dmalloc(8 * ny * 9);
    c.Pn = (double*)dmalloc(8 * (size_t)ny * nv * nv);
    c.Bw = (double*)dmalloc(8 * (size_t)ny * 9 * nv * nv);
    c.qref = (double*)dmalloc(8 * nv);
    c.w = (double*)dmalloc(8 * ny);
    c.w2 = (double*)dmalloc(8 * nv);
    c.Tmap = (double*)dmalloc(8 * nv * nv);
    c.col = (double*)dmalloc(8 * nv);
    c.dpdq = (double*)dmalloc(8 * (size_t)ny * nv);
    c.rho = (double*)dmalloc(8 * ny);
    c.active = (int*)dmalloc(4 * nv);
    if (!c.work || !c.iwork || !c.dwork) { free(h); return nullptr; }
    return h;
}

void pse_destroy(void* hp) {
    Handle* h = (Handle*)hp;
    if (!h) return;
    Ctx& c = h->c;
    void* ps[] = {c.work, c.iwork, c.dwork, c.J, c.Jy, c.Jx, c.d1, c.d2, c.Pn, c.Bw,
                  c.qref, c.w, c.w2, c.Tmap, c.col, c.dpdq, c.rho, c.active,
                  h->d_in, h->d_cin, h->d_cout, h->d_dout, h->d_iout};
    for (void* p : ps) dfree(p);
    free(h);
}

void pse_set_station(void* hp, const double* J, const double* Jy, const double* Jx,
                     const double* d1, const double* d2, const double* Pn,
                     const double* Bw, const double* qref, const double* w,
                     const double* w2, int na, const int* active,
                     const double* Tmap, const double* col, int far_mode,
                     const double* dpdq, const double* rho, int kc, int ke,
                     int iu, int iv, int iw, int nonparallel, int mixed) {
    Handle* h = (Handle*)hp;
    Ctx& c = h->c;
    const int ny = c.ny, nv = c.nv;
    size_t Js = 8 * (size_t)NKEYS_K * ny * nv * nv;
    h2d(c.J, J, Js); h2d(c.Jy, Jy, Js); h2d(c.Jx, Jx, Js);
    h2d(c.d1, d1, 8 * ny * 9); h2d(c.d2, d2, 8 * ny * 9);
    h2d(c.Pn, Pn, 8 * (size_t)ny * nv * nv);
    h2d(c.Bw, Bw, 8 * (size_t)ny * 9 * nv * nv);
    h2d(c.qref, qref, 8 * nv); h2d(c.w, w, 8 * ny); h2d(c.w2, w2, 8 * nv);
    h2d(c.Tmap, Tmap, 8 * (size_t)nv * na); h2d(c.col, col, 8 * nv);
    h2d(c.dpdq, dpdq, 8 * (size_t)ny * nv); h2d(c.rho, rho, 8 * ny);
    h2d(c.active, active, 4 * na);
    c.na = na; c.far_mode = far_mode; c.kc = kc; c.ke = ke;
    c.iu = iu; c.iv = iv; c.iw = iw; c.nonparallel = nonparallel; c.mixed = mixed;
}

// march every mode of the batch through one station
int pse_march(void* hp, int B, const double* omega, const double* beta,
              const double* by, const double* bx, const double* s_stab,
              const double* alpha0, const double* ha, const double* past,
              const double* qstart, double cbl, double dx, double tol,
              int alpha_iter, double* alpha_out, double* q_out,
              double* diag_out, int* iters, int* flags) {
    Handle* h = (Handle*)hp;
    Ctx& c = h->c;
    if (B > c.Bmax) return -1;
    const int ny = c.ny, n = c.n;
    size_t nd = (size_t)B * (1 + 3 * ny + 1);
    double* din = grow(h->d_in, h->d_in_sz, nd);
    h2d(din, omega, 8 * B);
    h2d(din + B, beta, 8 * (size_t)B * ny);
    h2d(din + B + (size_t)B * ny, by, 8 * (size_t)B * ny);
    h2d(din + B + 2 * (size_t)B * ny, bx, 8 * (size_t)B * ny);
    h2d(din + B + 3 * (size_t)B * ny, s_stab, 8 * B);
    size_t ncin = (size_t)B * (2 + 2 * n);
    cd* cin = grow(h->d_cin, h->d_cin_sz, ncin);
    h2d(cin, alpha0, 16 * B);
    h2d(cin + B, ha, 16 * B);
    h2d(cin + 2 * B, past, 16 * (size_t)B * n);
    h2d(cin + 2 * B + (size_t)B * n, qstart, 16 * (size_t)B * n);
    cd* cout = grow(h->d_cout, h->d_cout_sz, (size_t)B * (1 + n));
    double* dout = grow(h->d_dout, h->d_dout_sz, (size_t)4 * B);
    int* iout = grow(h->d_iout, h->d_iout_sz, (size_t)2 * B);
    MarchIn in;
    in.omega = din; in.beta = din + B; in.by = din + B + (size_t)B * ny;
    in.bx = din + B + 2 * (size_t)B * ny; in.s_stab = din + B + 3 * (size_t)B * ny;
    in.alpha0 = cin; in.ha = cin + B; in.past = cin + 2 * B;
    in.qstart = cin + 2 * B + (size_t)B * n;
    in.cbl = cbl; in.dx = dx; in.tol = tol; in.alpha_iter = alpha_iter;
    MarchOut out;
    out.alpha = cout; out.q = cout + B; out.diag = dout; out.iters = iout;
    out.flags = iout + B;
#ifdef __CUDACC__
    k_march<<<B, NT_MAX>>>(c, in, out);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) return -2;
#else
#pragma omp parallel for schedule(dynamic, 1)
    for (int bm = 0; bm < B; ++bm) {
        double sv[1]; int si[1]; cd sc[1];
        Blk b{0, 1, sv, si, sc};
        march_mode(c, bm, b, in, out);
    }
#endif
    d2h(alpha_out, cout, 16 * B);
    d2h(q_out, cout + B, 16 * (size_t)B * n);
    d2h(diag_out, dout, 8 * (size_t)4 * B);
    d2h(iters, iout, 4 * B);
    d2h(flags, iout + B, 4 * B);
    return 0;
}

// (P (L + cbl Mt) + BC) q = -P (Mt past + forcing) for every mode of the batch
int pse_solve(void* hp, int B, const double* omega, const double* beta, const double* by,
              const double* bx, const double* s_stab, const double* alpha,
              const double* dadx, const int* m0, const int* neumann, const double* past,
              const double* forcing, double cbl, double* q_out, int* flags) {
    Handle* h = (Handle*)hp;
    Ctx& c = h->c;
    if (B > c.Bmax) return -1;
    const int ny = c.ny, n = c.n;
    size_t nd = (size_t)B * (2 + 3 * ny);
    double* din = grow(h->d_in, h->d_in_sz, nd);
    h2d(din, omega, 8 * B);
    h2d(din + B, beta, 8 * (size_t)B * ny);
    h2d(din + B + (size_t)B * ny, by, 8 * (size_t)B * ny);
    h2d(din + B + 2 * (size_t)B * ny, bx, 8 * (size_t)B * ny);
    h2d(din + B + 3 * (size_t)B * ny, s_stab, 8 * B);
    size_t ncin = (size_t)B * (2 + 2 * n);
    cd* cin = grow(h->d_cin, h->d_cin_sz, ncin);
    h2d(cin, alpha, 16 * B);
    h2d(cin + B, dadx, 16 * B);
    h2d(cin + 2 * B, past, 16 * (size_t)B * n);
    h2d(cin + 2 * B + (size_t)B * n, forcing, 16 * (size_t)B * n);
    cd* cout = grow(h->d_cout, h->d_cout_sz, (size_t)B * (1 + n));
    int* iout = grow(h->d_iout, h->d_iout_sz, (size_t)3 * B);
    h2d(iout + B, m0, 4 * B);
    h2d(iout + 2 * B, neumann, 4 * B);
    SolveIn in;
    in.omega = din; in.beta = din + B; in.by = din + B + (size_t)B * ny;
    in.bx = din + B + 2 * (size_t)B * ny; in.s_stab = din + B + 3 * (size_t)B * ny;
    in.alpha = cin; in.dadx = cin + B; in.past = cin + 2 * B;
    in.forcing = cin + 2 * B + (size_t)B * n;
    in.m0 = iout + B; in.neumann = iout + 2 * B; in.cbl = cbl;
#ifdef __CUDACC__
    k_solve<<<B, NT_MAX>>>(c, in, cout, iout);
    if (cudaDeviceSynchronize() != cudaSuccess) return -2;
#else
#pragma omp parallel for schedule(dynamic, 1)
    for (int bm = 0; bm < B; ++bm) {
        double sv[1]; int si[1]; cd sc[1];
        Blk b{0, 1, sv, si, sc};
        solve_mode(c, bm, b, in, cout, iout);
    }
#endif
    d2h(q_out, cout, 16 * (size_t)B * n);
    d2h(flags, iout, 4 * B);
    return 0;
}

// LST start for every mode of the batch
int pse_lst(void* hp, int B, const double* omega, const double* beta,
            const double* by, const double* sigma, int k, int m,
            double c_lo, double c_hi, double ff_max, double pwall_min,
            double u_e, double newton_tol, int newton_it, double d_rel,
            double* alpha_out, double* q_out, double* diag_out) {
    Handle* h = (Handle*)hp;
    Ctx& c = h->c;
    if (B > c.Bmax || m > c.kryl_m || m > 70) return -1;
    const int ny = c.ny, n = c.n;
    double* din = grow(h->d_in, h->d_in_sz, (size_t)B * (1 + 2 * ny));
    h2d(din, omega, 8 * B);
    h2d(din + B, beta, 8 * (size_t)B * ny);
    h2d(din + B + (size_t)B * ny, by, 8 * (size_t)B * ny);
    cd* cin = grow(h->d_cin, h->d_cin_sz, (size_t)B);
    h2d(cin, sigma, 16 * B);
    cd* cout = grow(h->d_cout, h->d_cout_sz, (size_t)B * (1 + n));
    double* dout = grow(h->d_dout, h->d_dout_sz, (size_t)8 * B);
    LstIn in;
    in.omega = din; in.beta = din + B; in.by = din + B + (size_t)B * ny;
    in.sigma = cin; in.qguess = nullptr; in.k = k; in.m = m; in.newton_it = newton_it;
    in.c_lo = c_lo; in.c_hi = c_hi; in.ff_max = ff_max; in.pwall_min = pwall_min;
    in.u_e = u_e; in.newton_tol = newton_tol; in.d_rel = d_rel;
    LstOut out;
    out.alpha = cout; out.q = cout + B; out.diag = dout;
#ifdef __CUDACC__
    k_lst<<<B, NT_MAX>>>(c, in, out);
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) return -2;
#else
#pragma omp parallel for schedule(dynamic, 1)
    for (int bm = 0; bm < B; ++bm) {
        double sv[1]; int si[1]; cd sc[1];
        Blk b{0, 1, sv, si, sc};
        lst_mode(c, bm, b, in, out);
    }
#endif
    d2h(alpha_out, cout, 16 * B);
    d2h(q_out, cout + B, 16 * (size_t)B * n);
    d2h(diag_out, dout, 8 * (size_t)8 * B);
    return 0;
}

// Newton continuation from given (alpha, vector) for every mode of the batch
int pse_lst_newton(void* hp, int B, const double* omega, const double* beta,
                   const double* by, const double* alpha0, const double* qguess,
                   double u_e, double newton_tol, int newton_it, double d_rel,
                   double* alpha_out, double* q_out, double* diag_out) {
    Handle* h = (Handle*)hp;
    Ctx& c = h->c;
    if (B > c.Bmax) return -1;
    const int ny = c.ny, n = c.n;
    double* din = grow(h->d_in, h->d_in_sz, (size_t)B * (1 + 2 * ny));
    h2d(din, omega, 8 * B);
    h2d(din + B, beta, 8 * (size_t)B * ny);
    h2d(din + B + (size_t)B * ny, by, 8 * (size_t)B * ny);
    cd* cin = grow(h->d_cin, h->d_cin_sz, (size_t)B * (1 + n));
    h2d(cin, alpha0, 16 * B);
    h2d(cin + B, qguess, 16 * (size_t)B * n);
    cd* cout = grow(h->d_cout, h->d_cout_sz, (size_t)B * (1 + n));
    double* dout = grow(h->d_dout, h->d_dout_sz, (size_t)8 * B);
    LstIn in;
    in.omega = din; in.beta = din + B; in.by = din + B + (size_t)B * ny;
    in.sigma = cin; in.qguess = cin + B; in.k = 0; in.m = 0; in.newton_it = newton_it;
    in.c_lo = 0; in.c_hi = 0; in.ff_max = 0; in.pwall_min = 0;
    in.u_e = u_e; in.newton_tol = newton_tol; in.d_rel = d_rel;
    LstOut out;
    out.alpha = cout; out.q = cout + B; out.diag = dout;
#ifdef __CUDACC__
    k_lst<<<B, NT_MAX>>>(c, in, out);
    if (cudaDeviceSynchronize() != cudaSuccess) return -2;
#else
#pragma omp parallel for schedule(dynamic, 1)
    for (int bm = 0; bm < B; ++bm) {
        double sv[1]; int si[1]; cd sc[1];
        Blk b{0, 1, sv, si, sc};
        lst_mode(c, bm, b, in, out);
    }
#endif
    d2h(alpha_out, cout, 16 * B);
    d2h(q_out, cout + B, 16 * (size_t)B * n);
    d2h(diag_out, dout, 8 * (size_t)8 * B);
    return 0;
}

// standalone far-field rows (testing): R0, R1, R2 (m x m complex), col (m)
int pse_farfield_rows(int m, const double* R0, const double* R1, const double* R2,
                      const double* col, double* C0) {
    cd* buf = (cd*)calloc((size_t)8 * 72 * 72 + 3 * m * m, sizeof(cd));
    int* ib = (int*)calloc(4 * 72, sizeof(int));
    cd* r0 = buf + 8 * 72 * 72;
    cd* r1 = r0 + m * m;
    cd* r2 = r1 + m * m;
    memcpy(r0, R0, 16 * m * m); memcpy(r1, R1, 16 * m * m); memcpy(r2, R2, 16 * m * m);
    int fb = farfield_rows_small(r0, r1, r2, m, col, (cd*)C0, buf, ib);
    free(buf); free(ib);
    return fb;
}

// standalone small eigen-solver (testing)
int pse_eig_small(int n, const double* A, double* w, double* V) {
    cd* a = (cd*)calloc((size_t)n * n * 2 + 2 * n, sizeof(cd));
    memcpy(a, A, 16 * (size_t)n * n);
    cd* Q = a + (size_t)n * n;
    cd* tmp = Q + (size_t)n * n;
    int r = schur_eig(a, n, Q, (cd*)V, (cd*)w, tmp);
    free(a);
    return r;
}

#ifndef __CUDACC__
// debugging (CPU build): assemble mode 0 at alpha and solve G x = y
int pse_debug(void* hp, const double* omega, const double* beta, const double* by,
              const double* bx, const double* alpha, const double* ha, double cbl,
              double dx, const double* y, double* G_out, double* G1_out,
              double* x_out) {
    Handle* h = (Handle*)hp;
    Ctx& c = h->c;
    double sv[1]; int si[1]; cd sc[1];
    Blk b{0, 1, sv, si, sc};
    Work W = work_of(c, 0);
    KMode md;
    md.omega = omega[0]; md.beta = beta; md.by = by; md.bx = bx;
    md.alpha = *(const cd*)alpha; md.far_alpha = md.alpha;
    md.dadx = (md.alpha - *(const cd*)ha) / dx;
    md.cbl = cbl; md.sst = 0.0; md.nonpar = c.nonparallel; md.with_M = 1;
    int ff = 0;
    assemble(c, b, md, W.G, W.G1, W.small, W.ism, &ff);
    size_t gsz = (size_t)c.ny * 9 * c.nv * c.nv;
    memcpy(G_out, W.G, 16 * gsz);
    memcpy(G1_out, W.G1, 16 * gsz);
    row_scale(c, b, W.G, W.rrow);
    int f = band_factor(c, b, W.G, W.rrow, W);
    scaled_solve(c, b, W, (const cd*)y, (cd*)x_out, W.v3);
    return f * 10 + ff;
}
int pse_debug_op(void* hp, const double* omega, const double* beta, const double* by,
                 const double* sigma, const double* v, double* x) {
    Handle* h = (Handle*)hp;
    Ctx& c = h->c;
    double sv[1]; int si[1]; cd sc[1];
    Blk b{0, 1, sv, si, sc};
    Work W = work_of(c, 0);
    LstIn in;
    in.omega = omega; in.beta = beta; in.by = by; in.sigma = (const cd*)sigma;
    in.k = 0; in.m = 0;
    // reuse the set-up part of lst_mode by running it with m = 0 is not
    // possible; replicate the assembly here
    const int ny = c.ny, nv = c.nv, nn = nv * nv;
    cd sg = *(const cd*)sigma;
    int ff = 0;
    assemble_lst(c, b, W, sg, sg, omega[0], beta, by, &ff);
    for (int e = 0; e < ny * nn; ++e) {
        int j = e / nn, a = (e / nv) % nv, k = e % nv;
        Coef q0 = coef(c, j, a, k, C(0.0), beta[j], by[j], 0.0, omega[0], C(0.0), 0, 1);
        Coef qp = coef(c, j, a, k, C(1.0), beta[j], by[j], 0.0, omega[0], C(0.0), 0, 1);
        Coef qm = coef(c, j, a, k, C(-1.0), beta[j], by[j], 0.0, omega[0], C(0.0), 0, 1);
        cd A1d = 0.5 * (qp.L0 - qm.L0), A2d = 0.5 * (qp.L0 + qm.L0) - q0.L0;
        cd A1o = 0.5 * (qp.L1 - qm.L1);
        for (int o = 0; o < 9; ++o) {
            size_t ix = ((size_t)(j * 9 + o) * nv + a) * nv + k;
            W.G1[ix] = c.d1[j * 9 + o] * A1o + (o == 4 ? A1d : C(0.0));
            W.G2[ix] = o == 4 ? A2d : C(0.0);
        }
    }
    for (size_t e = 0; e < (size_t)ny * 9 * nv; ++e) {
        int j = (int)(e / (9 * nv)), o = (int)((e / nv) % 9), k = (int)(e % nv);
        cd c1[32], c2[32];
        for (int a = 0; a < nv; ++a) {
            c1[a] = W.G1[((size_t)(j * 9 + o) * nv + a) * nv + k];
            c2[a] = W.G2[((size_t)(j * 9 + o) * nv + a) * nv + k];
        }
        for (int a = 0; a < nv; ++a) {
            cd s1 = C(0.0), s2 = C(0.0);
            for (int r = 0; r < nv; ++r) {
                double p = c.Pn[((size_t)j * nv + a) * nv + r];
                if (p != 0.0) { s1 += p * c1[r]; s2 += p * c2[r]; }
            }
            W.G1[((size_t)(j * 9 + o) * nv + a) * nv + k] = s1;
            W.G2[((size_t)(j * 9 + o) * nv + a) * nv + k] = s2;
        }
    }
    row_scale(c, b, W.G, W.rrow);
    band_factor(c, b, W.G, W.rrow, W);
    lst_op(c, b, W, sg, (const cd*)v, (cd*)x);
    (void)in;
    return 0;
}
#endif

}  // extern "C"
