// NEMO Navier-Stokes fluxes in body-fitted orthogonal coordinates and their
// complex-step Jacobians.  Port of pse/fluxes.py and pse/jacobians.py.
//   R = dU/dt + d(lF)/ds + dG/dn + dH/dz + E(q, grad q)
#pragma once
#include "gas.hpp"

namespace pse {

struct MetricPt {
    double l, kap, a_s, a_n, dl_ds;
};

struct Model {
    int viscous, diffusion, thermal_noneq;
};

// U = [rho_s, rho u, rho v, rho w, rho E, rho Eve]
HD inline void conservative(const Gas& g, const cd* q, cd* U) {
    const int ns = g.ns;
    cd rho = density(g, q);
    cd u = q[g.i_u], v = q[g.i_v], w = q[g.i_w];
    cd rE, rEve;
    energies(g, q, q[g.i_T], q[g.i_Tv], rE, rEve);
    for (int s = 0; s < ns; ++s) U[s] = q[s];
    U[g.i_u] = rho * u;
    U[g.i_v] = rho * v;
    U[g.i_w] = rho * w;
    U[g.i_T] = rE + 0.5 * rho * (u * u + v * v + w * w);
    U[g.i_Tv] = rEve;
}

HD inline void source(const Gas& g, const Model& md, const cd* q, cd* S) {
    for (int k = 0; k < g.nv; ++k) S[k] = C(0.0);
    cd omega[NSM];
    for (int s = 0; s < g.ns; ++s) omega[s] = C(0.0);
    if (!g.frozen) {
        production_rates(g, q, q[g.i_T], q[g.i_Tv], omega);
        for (int s = 0; s < g.ns; ++s) S[s] = omega[s];
    }
    if (md.thermal_noneq) S[g.i_Tv] = source_ve(g, q, q[g.i_T], q[g.i_Tv], omega);
}

// trans: optional frozen transport (mu, ktr, kve, D[ns]) as in the Python
// gradient-Jacobian pass; nullptr -> evaluated at q.
HD inline void fluxes(const Gas& g, const Model& md, const cd* q, const cd* qx,
                      const cd* qy, const cd* qz, const MetricPt& m, int node,
                      const cd* trans, bool with_source, cd* lF, cd* G, cd* H,
                      cd* E) {
    const int ns = g.ns, nv = g.nv;
    const int iu = g.i_u, iv = g.i_v, iw = g.i_w, iT = g.i_T, iV = g.i_Tv;
    const cd* rs = q;
    cd u = q[iu], v = q[iv], w = q[iw], T = q[iT], Tv = q[iV];
    cd rho = density(g, rs);
    cd p = pressure(g, rs, T, Tv);
    cd rE, rEve;
    energies(g, rs, T, Tv, rE, rEve);
    cd ke = 0.5 * (u * u + v * v + w * w);
    cd rH = rE + rho * ke + p;
    cd eve_m = rEve / rho;
    cd gx[NVM], gy[NVM], gz[NVM];
    for (int k = 0; k < nv; ++k) { gx[k] = m.l * qx[k]; gy[k] = qy[k]; gz[k] = qz[k]; }
    cd F[NVM];
    for (int s = 0; s < ns; ++s) { F[s] = rs[s] * u; G[s] = rs[s] * v; H[s] = rs[s] * w; }
    cd Pss = rho * u * u + p, Pnn = rho * v * v + p, Ppp = rho * w * w + p;
    cd Psn = rho * u * v, Psp = rho * u * w, Pnp = rho * v * w;
    cd Fe = rH * u, Ge = rH * v, He = rH * w;
    cd Fv = rho * eve_m * u, Gv = rho * eve_m * v, Hv = rho * eve_m * w;
    if (md.viscous) {
        cd mu, ktr, kve, Ds[NSM];
        if (trans) {
            mu = trans[0]; ktr = trans[1]; kve = trans[2];
            for (int s = 0; s < ns; ++s) Ds[s] = trans[3 + s];
        } else {
            transport(g, rs, T, Tv, node, mu, ktr, kve, Ds);
        }
        cd ux = gx[iu], vx = gx[iv], wx = gx[iw];
        cd uy = gy[iu], vy = gy[iv], wy = gy[iw];
        cd uz = gz[iu], vz = gz[iv], wz = gz[iw];
        cd ess = ux + m.kap * v;
        cd enn = vy;
        cd epp = wz + m.a_s * u + m.a_n * v;
        cd esn = 0.5 * (uy - m.kap * u + vx);
        cd esp = 0.5 * (wx - m.a_s * w + uz);
        cd enp = 0.5 * (wy - m.a_n * w + vz);
        cd div = ess + enn + epp;
        cd lam = (-2.0 / 3.0) * mu * div;
        cd tss = 2.0 * mu * ess + lam, tnn = 2.0 * mu * enn + lam, tpp = 2.0 * mu * epp + lam;
        cd tsn = 2.0 * mu * esn, tsp = 2.0 * mu * esp, tnp = 2.0 * mu * enp;
        Pss -= tss; Pnn -= tnn; Ppp -= tpp; Psn -= tsn; Psp -= tsp; Pnp -= tnp;
        Fe = Fe - (u * tss + v * tsn + w * tsp) - ktr * gx[iT] - kve * gx[iV];
        Ge = Ge - (u * tsn + v * tnn + w * tnp) - ktr * gy[iT] - kve * gy[iV];
        He = He - (u * tsp + v * tnp + w * tpp) - ktr * gz[iT] - kve * gz[iV];
        Fv = Fv - kve * gx[iV];
        Gv = Gv - kve * gy[iV];
        Hv = Hv - kve * gz[iV];
        if (md.diffusion) {
            cd hs[NSM], evs[NSM], Y[NSM];
            for (int s = 0; s < ns; ++s) {
                hs[s] = h_s(g, s, T, Tv);
                evs[s] = e_ve_s(g, s, Tv);
                Y[s] = rs[s] / rho;
            }
            const cd* grads[3] = {gx, gy, gz};
            cd* fl[3] = {F, G, H};
            for (int d = 0; d < 3; ++d) {
                const cd* gr = grads[d];
                cd drho = gr[0];
                for (int s = 1; s < ns; ++s) drho += gr[s];
                cd vs[NSM], vsum = C(0.0);
                for (int s = 0; s < ns; ++s) {
                    cd dY = gr[s] / rho - rs[s] * drho / (rho * rho);
                    vs[s] = rho * Ds[s] * dY;
                    vsum += vs[s];
                }
                cd eh = C(0.0), ev = C(0.0);
                for (int s = 0; s < ns; ++s) {
                    cd J = -(vs[s] - Y[s] * vsum);
                    fl[d][s] += J;
                    eh += J * hs[s];
                    ev += J * evs[s];
                }
                if (d == 0) { Fe += eh; Fv += ev; }
                else if (d == 1) { Ge += eh; Gv += ev; }
                else { He += eh; Hv += ev; }
            }
        }
    }
    F[iu] = Pss; F[iv] = Psn; F[iw] = Psp; F[iT] = Fe; F[iV] = Fv;
    G[iu] = Psn; G[iv] = Pnn; G[iw] = Pnp; G[iT] = Ge; G[iV] = Gv;
    H[iu] = Psp; H[iv] = Pnp; H[iw] = Ppp; H[iT] = He; H[iV] = Hv;
    double ksum = m.kap + m.a_n;
    for (int k = 0; k < nv; ++k) E[k] = m.a_s * F[k] + ksum * G[k] - m.dl_ds * F[k];
    E[iu] += m.kap * Psn - m.a_s * Ppp;
    E[iv] += -m.kap * Pss - m.a_n * Ppp;
    E[iw] += m.a_s * Psp + m.a_n * Pnp;
    if (with_source) {
        cd S[NVM];
        source(g, md, q, S);
        for (int k = 0; k < nv; ++k) E[k] -= S[k];
    }
    for (int k = 0; k < nv; ++k) lF[k] = m.l * F[k];
}

// Jacobian keys, same order as pse.jacobians.KEYS
enum { K_GAM = 0, K_A, K_AX, K_AY, K_AZ, K_B, K_BX, K_BY, K_BZ,
       K_C, K_CX, K_CY, K_CZ, K_EQ, K_EX, K_EY, K_EZ, NKEYS };

constexpr double CS_H = 1.0e-30;

// One (node, perturbation) task of the complex-step Jacobians.  pert in
// [0, nv): state; [nv, 2nv): qx; [2nv, 3nv): qy; [3nv, 4nv): qz.
// J layout [17][ny][nv][nv] (row = equation, col = variable).
HD inline void jacobian_task(const Gas& g, const Model& md, const double* q,
                             const double* qx, const double* qy, const double* qz,
                             const MetricPt& m, int node, int ny, int pert,
                             double* J) {
    const int nv = g.nv, ns = g.ns;
    cd Q[NVM], X[NVM], Y[NVM], Z[NVM];
    for (int k = 0; k < nv; ++k) {
        Q[k] = C(q[k]); X[k] = C(qx[k]); Y[k] = C(qy[k]); Z[k] = C(qz[k]);
    }
    int fam = pert / nv, k = pert % nv;
    cd lF[NVM], G[NVM], H[NVM], E[NVM];
    auto put = [&](int key, const cd* v) {
        for (int a = 0; a < nv; ++a)
            J[(((size_t)key * ny + node) * nv + a) * nv + k] = v[a].i / CS_H;
    };
    if (fam == 0) {
        Q[k].i = CS_H;
        cd U[NVM];
        conservative(g, Q, U);
        fluxes(g, md, Q, X, Y, Z, m, node, nullptr, true, lF, G, H, E);
        put(K_GAM, U); put(K_A, lF); put(K_B, G); put(K_C, H); put(K_EQ, E);
        return;
    }
    // gradient Jacobians with transport frozen at the real state
    cd tr[3 + NSM];
    if (md.viscous) {
        cd D[NSM];
        transport(g, Q, Q[g.i_T], Q[g.i_Tv], node, tr[0], tr[1], tr[2], D);
        for (int s = 0; s < ns; ++s) tr[3 + s] = D[s];
    }
    cd* P = fam == 1 ? X : (fam == 2 ? Y : Z);
    P[k].i = CS_H;
    fluxes(g, md, Q, X, Y, Z, m, node, md.viscous ? tr : nullptr, false, lF, G, H, E);
    int base = fam == 1 ? K_AX : (fam == 2 ? K_AY : K_AZ);
    put(base, lF); put(base + 4, G); put(base + 8, H);
    put(fam == 1 ? K_EX : (fam == 2 ? K_EY : K_EZ), E);
}

}  // namespace pse
