// Two-temperature AIR-7 gas models of SU2-NEMO: SU2TCLib and Mutation++.
// Port of pse/gas/{base,su2tclib,mutationpp}.py.  Every routine is analytic
// in (rho_s, T, Tv) so that complex-step derivatives are exact, and is
// callable on host and device.  Species order: e-, N2, O2, NO, N, O, NO+.
#pragma once
#include "core.hpp"

namespace pse {

constexpr int NSM = 7;          // species
constexpr int NVM = NSM + 5;    // unknowns per node
constexpr int NLV = 48;         // max electronic levels
constexpr int NRM = 22;         // max reactions

enum Library { LIB_SU2 = 0, LIB_MPP = 1 };
enum Transport { TR_WILKE = 0, TR_GUPTAYOS = 1, TR_SUTHERLAND = 2, TR_CE = 3 };

// SU2 constants
constexpr double SU2_RU = 8.3144598, SU2_KB = 1.3806503e-23, SU2_NA = 6.0221415e23;
constexpr double SU2_E_CGS = 4.8032047e-10, SU2_PI = 3.14159265358979323846;
// Mutation++ constants
constexpr double MPP_NA = 6.0221415e23, MPP_KB = 1.3806503e-23;
constexpr double MPP_RU = MPP_NA * MPP_KB, MPP_ONEATM = 101325.0;

// Local first-order expansion of external transport (Mutation++) at the
// wall-normal nodes of one station: f = f0 + df . (x - base).
struct TaylorTransport {
    int n;            // nodes
    const double* base;   // [ns+2][n]
    const double* f0;     // [3+ns][n]
    const double* df;     // [3+ns][ns+2][n]
};

// Everything SU2TCLib's transport needs, with SU2's own species data.  For
// the Mutation++ model without the Mutation++ library this is the
// transport fallback (as in the Python reference).
struct SU2Tr {
    int ns, i_e, transport, gy_bug;
    double MW[NSM], MM[NSM], Rs[NSM], rot[NSM], thetav[NSM], cvtr[NSM];
    int nel[NSM];
    double elth[NSM * NLV], elg[NSM * NLV];
    double blot[NSM * 3], om11[NSM * NSM * 4], om22[NSM * NSM * 4];
    double cD1A, cC1A, cc1A, cD2A, cC2A, cc2A, cD1R, cC1R, cc1R, cD2R, cC2R, cc2R;
    double sMuRef, sKRef, sSm, sSk, sTref;
};

struct Gas {
    int lib, ns, nv, i_e, i_u, i_v, i_w, i_T, i_Tv;
    int transport, frozen, gy_bug;
    double RU;
    double MW[NSM], MM[NSM], Rs[NSM], charge[NSM], cvtr[NSM], ef[NSM], hf[NSM];
    int is_e[NSM];
    // electronic levels (both libraries)
    int nel[NSM];
    double elth[NSM * NLV], elg[NSM * NLV];
    // SU2TCLib
    double rot[NSM], thetav[NSM], keq[7 * 6 * 5];
    int nr, rxR[NRM * 3], rxP[NRM * 3], keqg[NRM];
    double arC[NRM], arEta[NRM], arTh[NRM], tcfa[NRM], tcfb[NRM], tcba[NRM], tcbb[NRM];
    double rTmin, rEps, parkSig;
    SU2Tr tr;
    // Mutation++
    double linear[NSM], lnomt[NSM], mthv[NSM], hF_K[NSM], lnqtmw[NSM];
    int mnr, mtb[NRM], mkind[NRM];
    double mnuR[NRM * NSM], mnuP[NRM * NSM], meff[NRM * NSM], mA[NRM], mN[NRM], mTh[NRM];
    int nvib, vib_s[NSM], nheavy, heavy[NSM];
    double vib_a[NSM * NSM], vib_b[NSM * NSM], vib_omv[NSM];
    // optional external transport expansion (device/host pointers)
    TaylorTransport tay;
    int use_taylor;
};

// host-side construction (gas.cpp)
Gas make_gas(int library, int transport, bool frozen, bool gy_bug);
const char* species_name(const Gas& g, int s);
int species_index(const Gas& g, const char* name);

// ---------------------------------------------------------------- basics
HD inline cd density(const Gas& g, const cd* rs) {
    cd r = rs[0];
    for (int s = 1; s < g.ns; ++s) r += rs[s];
    return r;
}
HD inline cd molar_fractions(const Gas& g, const cd* rs, cd* X) {
    cd tot = C(0.0);
    for (int s = 0; s < g.ns; ++s) { X[s] = rs[s] / g.MW[s]; tot += X[s]; }
    for (int s = 0; s < g.ns; ++s) X[s] = X[s] / tot;
    return tot;
}
HD inline cd pressure(const Gas& g, const cd* rs, cd T, cd Tv) {
    cd p = C(0.0);
    for (int s = 0; s < g.ns; ++s) p += rs[s] * g.Rs[s] * (g.is_e[s] ? Tv : T);
    return p;
}

// ------------------------------------------------- species energy modes
HD inline cd el_energy_K(const Gas& g, int s, cd T, bool su2_form) {
    // su2_form: level 0 kept in the denominator only (SU2 loop from 1);
    // both forms are identical because theta_0 = 0.
    int n = g.nel[s];
    if (g.is_e[s] || n == 0) return C(0.0);
    const double* th = g.elth + s * NLV;
    const double* gg = g.elg + s * NLV;
    cd den = gg[0] * cexp(-th[0] / T);
    cd num = C(0.0);
    for (int k = 1; k < n; ++k) {
        cd e = gg[k] * cexp(-th[k] / T);
        num += th[k] * e;
        den += e;
    }
    (void)su2_form;
    return num / den;
}

HD inline cd e_vib_s(const Gas& g, int s, cd Tv) {
    double th = g.lib == LIB_SU2 ? g.thetav[s] : g.mthv[s];
    if (th == 0.0 || g.is_e[s]) return C(0.0);
    return g.Rs[s] * th / (cexp(th / Tv) - 1.0);
}
HD inline cd e_ve_s(const Gas& g, int s, cd Tv) {
    if (g.is_e[s]) return 1.5 * g.Rs[s] * Tv;
    return e_vib_s(g, s, Tv) + g.Rs[s] * el_energy_K(g, s, Tv, g.lib == LIB_SU2);
}
HD inline cd cv_ve_s(const Gas& g, int s, cd Tv) {
    if (g.is_e[s]) return C(1.5 * g.Rs[s]);
    cd c = C(0.0);
    double th = g.lib == LIB_SU2 ? g.thetav[s] : g.mthv[s];
    if (th != 0.0) {
        cd x = cexp(th / Tv);
        cd r = th / Tv;
        c += g.Rs[s] * r * r * x / sq(x - 1.0);
    }
    int n = g.nel[s];
    if (n > 1) {
        const double* tl = g.elth + s * NLV;
        const double* gg = g.elg + s * NLV;
        cd q0 = C(0.0), q1 = C(0.0), q2 = C(0.0);
        for (int k = 0; k < n; ++k) {
            cd e = gg[k] * cexp(-tl[k] / Tv);
            q0 += e; q1 += e * tl[k]; q2 += e * (tl[k] * tl[k]);
        }
        if (g.lib == LIB_SU2) c += g.Rs[s] * (q2 / q0 - sq(q1 / q0)) / (Tv * Tv);
        else c += g.Rs[s] * (q2 * q0 - q1 * q1) / (Tv * Tv * q0 * q0);
    }
    return c;
}
// species enthalpy per unit mass
HD inline cd h_s(const Gas& g, int s, cd T, cd Tv) {
    if (g.lib == LIB_SU2) return g.Rs[s] * T + g.cvtr[s] * T + g.hf[s] + e_ve_s(g, s, Tv);
    cd hs;
    if (g.is_e[s]) hs = 2.5 * Tv;
    else {
        double th = g.mthv[s];
        cd hv = th != 0.0 ? th / (cexp(th / Tv) - 1.0) : C(0.0);
        hs = 2.5 * T + g.linear[s] * T + hv + el_energy_K(g, s, Tv, false);
    }
    return g.Rs[s] * (hs + g.hF_K[s]);
}

HD inline void energies(const Gas& g, const cd* rs, cd T, cd Tv, cd& rE, cd& rEve) {
    rE = C(0.0); rEve = C(0.0);
    for (int s = 0; s < g.ns; ++s) {
        cd ev = e_ve_s(g, s, Tv);
        rE += rs[s] * (g.cvtr[s] * T + ev + g.ef[s]);
        rEve += rs[s] * ev;
    }
}
HD inline cd cv_tr(const Gas& g, const cd* rs) {
    cd c = C(0.0);
    for (int s = 0; s < g.ns; ++s) c += rs[s] * g.cvtr[s];
    return c;
}
HD inline cd cv_ve(const Gas& g, const cd* rs, cd Tv) {
    cd c = C(0.0);
    for (int s = 0; s < g.ns; ++s) c += rs[s] * cv_ve_s(g, s, Tv);
    return c;
}
HD inline cd sound_speed(const Gas& g, const cd* rs, cd T, cd Tv) {
    cd rho = density(g, rs), conc = C(0.0);
    for (int s = 0; s < g.ns; ++s) if (!g.is_e[s]) conc += rs[s] / g.MW[s];
    cd rcv = cv_tr(g, rs);
    cd p = pressure(g, rs, T, Tv);
    return csqrt((1.0 + g.RU * conc / rcv) * p / rho);
}
HD inline cd cp_frozen(const Gas& g, const cd* rs, cd T, cd Tv) {
    cd rho = density(g, rs), rR = C(0.0);
    for (int s = 0; s < g.ns; ++s) rR += rs[s] * g.Rs[s];
    (void)T;
    return (cv_tr(g, rs) + cv_ve(g, rs, Tv) + rR) / rho;
}

// ------------------------------------------------------------ SU2 kinetics
HD inline cd smoothT(const Gas& g, cd Tr) {
    return 0.5 * (Tr + g.rTmin + csqrt(sq(Tr - g.rTmin) + g.rEps * g.rEps));
}
HD inline void su2_keq(const Gas& g, int grp, cd n_cm3, cd* A) {
    double Nr = n_cm3.r;
    int pwr = (int)floor(log10(Nr > 1e-300 ? Nr : 1e-300));
    int idx = pwr - 14;
    int lo = idx < 0 ? 0 : (idx > 4 ? 4 : idx);
    int hi = lo + 1 < 5 ? lo + 1 : 5;
    const double* t = g.keq + grp * 30;
    double tmp1 = pow(10.0, (double)pwr), tmp2 = 10.0 * tmp1;
    for (int c = 0; c < 5; ++c) {
        if (idx == 0) A[c] = C(t[0 * 5 + c]);
        else if (idx >= 5 || idx < 0) A[c] = C(t[5 * 5 + c]);
        else {
            double alo = t[lo * 5 + c], ahi = t[hi * 5 + c];
            A[c] = (ahi - alo) / (tmp2 - tmp1) * (n_cm3 - tmp1) + alo;
        }
    }
}
HD inline cd cpowr(cd T, double a) { return a == 0.0 ? C(1.0) : (a == 1.0 ? T : cpow(T, a)); }

HD inline void su2_rates(const Gas& g, const cd* rs, cd T, cd Tv, cd* w) {
    for (int s = 0; s < g.ns; ++s) w[s] = C(0.0);
    if (g.frozen) return;
    cd conc[NSM];
    cd n_cm3 = C(0.0);
    for (int s = 0; s < g.ns; ++s) {
        conc[s] = rs[s] / (g.MW[s] * 1.0e6);
        n_cm3 += rs[s] / g.MM[s] * (SU2_NA * 1.0e3);
    }
    n_cm3 = n_cm3 * 1.0e-6;
    cd A[7][5];
    for (int k = 0; k < 7; ++k) su2_keq(g, k, n_cm3, A[k]);
    for (int j = 0; j < g.nr; ++j) {
        cd Trf = cpowr(T, g.tcfa[j]) * cpowr(Tv, g.tcfb[j]);
        cd Trb = cpowr(T, g.tcba[j]) * cpowr(Tv, g.tcbb[j]);
        cd Thf = smoothT(g, Trf), Thb = smoothT(g, Trb);
        cd* a = A[g.keqg[j]];
        cd x = 1.0e4 / Thb;
        cd keq = cexp(a[0] / x + a[1] + a[2] * clog(x) + a[3] * x + a[4] * x * x);
        cd kf = g.arC[j] * cexp(g.arEta[j] * clog(Thf)) * cexp(-g.arTh[j] / Thf);
        cd kb = g.arC[j] * cexp(g.arEta[j] * clog(Thb)) * cexp(-g.arTh[j] / Thb) / keq;
        cd f = kf, b = kb;
        for (int k = 0; k < 3; ++k) {
            if (g.rxR[j * 3 + k] >= 0) f = f * conc[g.rxR[j * 3 + k]];
            if (g.rxP[j * 3 + k] >= 0) b = b * conc[g.rxP[j * 3 + k]];
        }
        cd rate = (f - b) * 1.0e6;
        for (int k = 0; k < 3; ++k) {
            int sp = g.rxP[j * 3 + k];
            if (sp >= 0) w[sp] += g.MW[sp] * rate;
        }
        for (int k = 0; k < 3; ++k) {
            int sr = g.rxR[j * 3 + k];
            if (sr >= 0) w[sr] -= g.MW[sr] * rate;
        }
    }
}

HD inline cd su2_source_ve(const Gas& g, const cd* rs, cd T, cd Tv, const cd* omega) {
    cd X[NSM];
    cd conc = molar_fractions(g, rs, X);
    cd n_tot = conc * SU2_NA;
    cd p = pressure(g, rs, T, Tv);
    cd sig = g.parkSig * 2.5e9 / (T * T);
    cd Tm13 = cpow(T, -1.0 / 3.0);
    cd Q = C(0.0);
    for (int s = 0; s < g.ns; ++s) {
        double th = g.thetav[s];
        if (th == 0.0 || g.is_e[s]) continue;
        cd den = C(0.0);
        for (int r = 0; r < g.ns; ++r) {
            double mu = g.MM[s] * g.MM[r] / (g.MM[s] + g.MM[r]);
            double Asr = 1.16e-3 * sqrt(mu) * pow(th, 4.0 / 3.0);
            double Bsr = 0.015 * pow(mu, 0.25);
            cd tau = 101325.0 / p * cexp(Asr * (Tm13 - Bsr) - 18.42);
            den += X[r] / tau;
        }
        cd num = C(0.0);
        for (int r = 0; r < g.ns; ++r) num += X[r];
        cd tau_mw = num / den;
        cd cs = csqrt(8.0 * SU2_RU * T / (SU2_PI * g.MW[s]));
        cd tau_p = 1.0 / (sig * cs * n_tot);
        Q += rs[s] * (e_vib_s(g, s, T) - e_vib_s(g, s, Tv)) / (tau_mw + tau_p);
    }
    if (!g.frozen)
        for (int s = 0; s < g.ns; ++s) Q += omega[s] * e_vib_s(g, s, Tv);
    return Q;
}

// -------------------------------------------------------- MPP kinetics
HD inline void mpp_rate_T(int kind, cd T, cd Tv, cd& Tf, cd& Tb) {
    switch (kind) {
        case 0: Tf = csqrt(T * Tv); Tb = T; break;      // DISSOCIATION_M
        case 1: Tf = Tv; Tb = Tv; break;                // DISSOCIATION_E
        case 2: Tf = T; Tb = Tv; break;                 // ASSOCIATIVE_IONIZATION
        case 3: Tf = Tv; Tb = T; break;                 // IONIZATION_E
        default: Tf = T; Tb = T; break;                 // EXCHANGE
    }
}
HD inline cd mpp_g_over_RT(const Gas& g, int s, cd T) {
    cd hs;
    if (g.is_e[s]) hs = 2.5 * T;
    else {
        double th = g.mthv[s];
        cd hv = th != 0.0 ? th / (cexp(th / T) - 1.0) : C(0.0);
        hs = 2.5 * T + g.linear[s] * T + hv + el_energy_K(g, s, T, false);
    }
    cd h = (hs + g.hF_K[s]) / T;
    cd lT = clog(T);
    cd st = 2.5 * (1.0 + lT) - log(MPP_ONEATM) + g.lnqtmw[s];
    cd sr = C(0.0), sv = C(0.0), se = C(0.0);
    if (g.linear[s] > 0.0) {
        sr = g.linear[s] * (1.0 + lT - g.lnomt[s]);
        double th = g.mthv[s];
        cd f = cexp(th / T);
        sv = th / (f - 1.0) / T - clog(1.0 - 1.0 / f);
    }
    if (!g.is_e[s] && g.nel[s] > 0) {
        const double* tl = g.elth + s * NLV;
        const double* gg = g.elg + s * NLV;
        cd q0 = C(0.0), q1 = C(0.0);
        for (int k = 0; k < g.nel[s]; ++k) {
            cd e = gg[k] * cexp(-tl[k] / T);
            q0 += e; q1 += e * tl[k];
        }
        se = q1 / (q0 * T) + clog(q0);
    }
    return h - (st + sr + sv + se);
}

HD inline void mpp_rates(const Gas& g, const cd* rs, cd T, cd Tv, cd* w) {
    for (int s = 0; s < g.ns; ++s) w[s] = C(0.0);
    if (g.frozen) return;
    cd c[NSM];
    for (int s = 0; s < g.ns; ++s) c[s] = rs[s] / g.MW[s];
    cd gT[NSM], gTv[NSM];
    bool hT = false, hTv = false;
    for (int j = 0; j < g.mnr; ++j) {
        cd Tf, Tb;
        mpp_rate_T(g.mkind[j], T, Tv, Tf, Tb);
        bool bIsT = (g.mkind[j] == 0 || g.mkind[j] == 3 || g.mkind[j] == 4);
        cd* gg = bIsT ? gT : gTv;
        if (bIsT && !hT) { for (int s = 0; s < g.ns; ++s) gT[s] = mpp_g_over_RT(g, s, T); hT = true; }
        if (!bIsT && !hTv) { for (int s = 0; s < g.ns; ++s) gTv[s] = mpp_g_over_RT(g, s, Tv); hTv = true; }
        cd kf = g.mA[j] * cpowr(Tf, g.mN[j]) * cexp(-g.mTh[j] / Tf);
        cd kfb = g.mA[j] * cpowr(Tb, g.mN[j]) * cexp(-g.mTh[j] / Tb);
        cd val = clog(MPP_ONEATM / (MPP_RU * Tb));
        cd lnK = C(0.0);
        for (int s = 0; s < g.ns; ++s) {
            double nr = g.mnuR[j * NSM + s], np_ = g.mnuP[j * NSM + s];
            if (nr != 0.0) lnK += nr * (gg[s] - val);
            if (np_ != 0.0) lnK -= np_ * (gg[s] - val);
        }
        cd kb = kfb / cexp(lnK);
        cd f = kf, b = kb;
        for (int s = 0; s < g.ns; ++s) {
            double nr = g.mnuR[j * NSM + s], np_ = g.mnuP[j * NSM + s];
            for (int k = 0; k < (int)nr; ++k) f = f * c[s];
            for (int k = 0; k < (int)np_; ++k) b = b * c[s];
        }
        cd rate = f - b;
        if (g.mtb[j]) {
            cd m = C(0.0);
            for (int s = 0; s < g.ns; ++s)
                if (g.meff[j * NSM + s] != 0.0) m += g.meff[j * NSM + s] * c[s];
            rate = rate * m;
        }
        for (int s = 0; s < g.ns; ++s) {
            double np_ = g.mnuP[j * NSM + s];
            if (np_ != 0.0) w[s] += np_ * g.MW[s] * rate;
        }
        for (int s = 0; s < g.ns; ++s) {
            double nr = g.mnuR[j * NSM + s];
            if (nr != 0.0) w[s] -= nr * g.MW[s] * rate;
        }
    }
}

HD inline cd mpp_hV(const Gas& g, int s, cd T) {
    double th = g.mthv[s];
    return th != 0.0 ? th / (cexp(th / T) - 1.0) : C(0.0);
}

HD inline cd mpp_source_ve(const Gas& g, const cd* rs, cd T, cd Tv, const cd* omega) {
    cd X[NSM];
    cd conc = molar_fractions(g, rs, X);
    cd n_tot = conc * MPP_NA;
    cd p_atm = pressure(g, rs, T, Tv) / MPP_ONEATM;
    cd Tfac = cpow(T, -1.0 / 3.0);
    cd Xh = C(0.0);
    for (int k = 0; k < g.nheavy; ++k) Xh += X[g.heavy[k]];
    cd Q = C(0.0);
    for (int v = 0; v < g.nvib; ++v) {
        int s = g.vib_s[v];
        cd acc = C(0.0);
        for (int k = 0; k < g.nheavy; ++k)
            acc += X[g.heavy[k]] * cexp(g.vib_a[v * NSM + k] * (Tfac - g.vib_b[v * NSM + k]) - 18.42);
        cd tau_mw = acc / (Xh * p_atm);
        cd ci = csqrt(8.0 * MPP_RU * T / (PI * g.MW[s]));
        cd sig = g.vib_omv[v] * 2.5e9 / (T * T);
        cd tau_p = 1.0 / (n_tot * X[s] * ci * sig);
        cd de = g.Rs[s] * (mpp_hV(g, s, T) - mpp_hV(g, s, Tv));
        Q += rs[s] * de / (tau_mw + tau_p);
    }
    if (!g.frozen)
        for (int s = 0; s < g.ns; ++s) Q += omega[s] * e_ve_s(g, s, Tv);
    return Q;
}

HD inline void production_rates(const Gas& g, const cd* rs, cd T, cd Tv, cd* w) {
    if (g.lib == LIB_SU2) su2_rates(g, rs, T, Tv, w);
    else mpp_rates(g, rs, T, Tv, w);
}
HD inline cd source_ve(const Gas& g, const cd* rs, cd T, cd Tv, const cd* omega) {
    return g.lib == LIB_SU2 ? su2_source_ve(g, rs, T, Tv, omega)
                            : mpp_source_ve(g, rs, T, Tv, omega);
}

// SU2 vibrational-electronic heat capacity with SU2's species data
HD inline cd tr_cv_ve_s(const SU2Tr& g, int s, cd Tv) {
    if (s == g.i_e) return C(1.5 * g.Rs[s]);
    cd c = C(0.0);
    double th = g.thetav[s];
    if (th != 0.0) {
        cd x = cexp(th / Tv);
        cd r = th / Tv;
        c += g.Rs[s] * r * r * x / sq(x - 1.0);
    }
    int n = g.nel[s];
    if (n > 1) {
        const double* tl = g.elth + s * NLV;
        const double* gg = g.elg + s * NLV;
        cd q0 = C(0.0), q1 = C(0.0), q2 = C(0.0);
        for (int k = 0; k < n; ++k) {
            cd e = gg[k] * cexp(-tl[k] / Tv);
            q0 += e; q1 += e * tl[k]; q2 += e * (tl[k] * tl[k]);
        }
        c += g.Rs[s] * (q2 / q0 - sq(q1 / q0)) / (Tv * Tv);
    }
    return c;
}
HD inline cd tr_cv_ve(const SU2Tr& g, const cd* rs, cd Tv) {
    cd c = C(0.0);
    for (int s = 0; s < g.ns; ++s) c += rs[s] * tr_cv_ve_s(g, s, Tv);
    return c;
}

// ------------------------------------------------------- SU2 transport
HD inline cd su2_cross(const SU2Tr& g, int i, int j, cd T, bool d1, cd rho_e) {
    const double* O11 = g.om11 + (i * NSM + j) * 4;
    const double* O22 = g.om22 + (i * NSM + j) * 4;
    if (fabs(O11[0]) == 1.0) {
        double kb_cgs = SU2_KB * 1.0e7;
        cd ne = SU2_NA * 1.0e3 * rho_e / g.MM[g.i_e] * 1.0e-6;
        cd debye = csqrt(kb_cgs * T / 4.0 / SU2_PI / ne / (SU2_E_CGS * SU2_E_CGS));
        cd Ts = debye / ((SU2_E_CGS * SU2_E_CGS) / (kb_cgs * T));
        cd fac = 1.0e-20 * 5.0e15 * SU2_PI * sq(debye / T);
        double D, Cc, cc;
        if (O11[0] == 1.0 && d1) { D = g.cD1A; Cc = g.cC1A; cc = g.cc1A; }
        else if (O11[0] == -1.0 && d1) { D = g.cD1R; Cc = g.cC1R; cc = g.cc1R; }
        else if (O22[0] == 1.0 && !d1) { D = g.cD2A; Cc = g.cC2A; cc = g.cc2A; }
        else { D = g.cD2R; Cc = g.cC2R; cc = g.cc2R; }
        return fac * clog(D * Ts * (1.0 - Cc * cexp(-cc * Ts)) + 1.0);
    }
    const double* O = d1 ? O11 : O22;
    cd lT = clog(T);
    return 1.0e-20 * O[3] * cexp((O[0] * lT * lT + O[1] * lT + O[2]) * lT);
}
HD inline cd su2_delta(const SU2Tr& g, int i, int j, double Mi, double Mj, cd T, bool d1, cd rho_e) {
    cd Om = su2_cross(g, i, j, T, d1, rho_e);
    double c = d1 ? (8.0 / 3.0) : (16.0 / 5.0);
    cd dl = c * csqrt((2.0 * Mi * Mj) / (SU2_PI * SU2_RU * 1.0e3 * T * (Mi + Mj))) * Om;
    if (dl.r > 1e16) return C(1e16);
    return dl;
}

HD inline void su2_transport(const SU2Tr& g, const cd* rs, cd T, cd Tv, cd& mu, cd& ktr, cd& kve, cd* D) {
    const int ns = g.ns;
    cd rho = C(0.0);
    for (int s = 0; s < ns; ++s) rho += rs[s];
    cd rho_e = rs[g.i_e];
    if (g.transport == TR_GUPTAYOS) {
        double Na = SU2_NA * 1.0e3;
        mu = C(0.0);
        for (int i = 0; i < ns; ++i) {
            double Mi = g.MM[i];
            cd gi = rs[i] / (rho * Mi), den = C(0.0);
            for (int j = 0; j < ns; ++j) {
                cd gj = rs[j] / (rho * g.MM[j]);
                cd Tc = i == g.i_e ? Tv : T;
                den += gj * su2_delta(g, i, j, Mi, g.MM[j], Tc, false, rho_e);
            }
            mu += (Mi / Na * gi) / den;
        }
        cd Cvve = tr_cv_ve(g, rs, Tv) / rho, R = C(0.0);
        for (int s = 0; s < ns; ++s) R += g.Rs[s] * rs[s] / rho;
        ktr = C(0.0); kve = C(0.0);
        for (int i = 0; i < ns; ++i) {
            double Mi = g.MM[i], mi = Mi / Na;
            cd gi = rs[i] / (rho * Mi), dt = C(0.0), dr = C(0.0), dre = C(0.0);
            for (int j = 0; j < ns; ++j) {
                double Mj = g.MM[j], mj = Mj / Na;
                cd gj = (g.gy_bug ? rs[i] : rs[j]) / (rho * Mj);
                double a = 1.0 + (1.0 - mi / mj) * (0.45 - 2.54 * mi / mj) / ((1.0 + mi / mj) * (1.0 + mi / mj));
                cd Tc = (i == g.i_e || j == g.i_e) ? Tv : T;
                cd d1 = su2_delta(g, i, j, Mi, Mj, Tc, true, rho_e);
                cd d2 = su2_delta(g, i, j, Mi, Mj, Tc, false, rho_e);
                dt += (j == g.i_e ? 3.54 : a) * gj * d2;
                dr += gj * d1;
                dre += gj * d2;
            }
            if (i != g.i_e) ktr += 15.0 / 4.0 * SU2_KB * gi / dt;
            if (g.rot[i] != 0.0) {
                ktr += SU2_KB * gi / dr;
                kve += SU2_KB * Cvve / R * gi / dr;
            }
            if (i == g.i_e) kve += 15.0 / 4.0 * SU2_KB * gi / (1.45 * dre);
        }
        cd p = C(0.0), gt = C(0.0);
        for (int s = 0; s < ns; ++s) p += rs[s] * g.Rs[s] * (s == g.i_e ? Tv : T);
        for (int s = 0; s < ns; ++s) gt += rs[s] / (rho * g.MM[s]);
        for (int i = 0; i < ns; ++i) {
            double Mi = g.MM[i];
            cd gi = rs[i] / (rho * Mi), den = C(0.0);
            for (int j = 0; j < ns; ++j) {
                if (j == i) continue;
                cd gj = rs[j] / (rho * g.MM[j]);
                cd Tc = i == g.i_e ? Tv : T;
                cd d1 = su2_delta(g, i, j, Mi, g.MM[j], Tc, true, rho_e);
                den += gj / (SU2_KB * Tc / (p * d1));
            }
            D[i] = gt * gt * Mi * (1.0 - Mi * gi) / den;
        }
        return;
    }
    cd X[NSM], ctot = C(0.0);
    for (int s = 0; s < ns; ++s) { X[s] = rs[s] / g.MW[s]; ctot += X[s]; }
    for (int s = 0; s < ns; ++s) X[s] = X[s] / ctot;
    cd lT = clog(T);
    cd mus[NSM], phis[NSM];
    for (int s = 0; s < ns; ++s)
        mus[s] = 0.1 * cexp((g.blot[s * 3] * lT + g.blot[s * 3 + 1]) * lT + g.blot[s * 3 + 2]);
    for (int i = 0; i < ns; ++i) {
        cd acc = C(0.0);
        for (int j = 0; j < ns; ++j) {
            cd t1 = 1.0 + csqrt(mus[i] / mus[j]) * pow(g.MM[j] / g.MM[i], 0.25);
            double t2 = sqrt(8.0 * (1.0 + g.MM[i] / g.MM[j]));
            acc += X[j] * t1 * t1 / t2;
        }
        phis[i] = acc;
    }
    if (g.transport == TR_SUTHERLAND) {
        cd Tn = T / g.sTref;
        mu = g.sMuRef * Tn * csqrt(Tn) * (g.sTref + g.sSm) / (T + g.sSm);
        ktr = g.sKRef * Tn * csqrt(Tn) * (g.sTref + g.sSk) / (T + g.sSk);
        cd cvt = C(0.0);
        for (int s = 0; s < ns; ++s) cvt += rs[s] * g.cvtr[s];
        kve = tr_cv_ve(g, rs, Tv) / cvt * ktr;
    } else {
        mu = C(0.0); ktr = C(0.0); kve = C(0.0);
        for (int s = 0; s < ns; ++s) {
            mu += X[s] * mus[s] / phis[s];
            cd ks = mus[s] * ((15.0 / 4.0 + 0.5 * g.rot[s]) * g.Rs[s]);
            ktr += X[s] * ks / phis[s];
            kve += X[s] * mus[s] * tr_cv_ve_s(g, s, Tv) / phis[s];
        }
    }
    // WBE diffusion
    cd M = C(0.0);
    for (int s = 0; s < ns; ++s) M += g.MM[s] * X[s];
    M = M * 1.0e-3;
    cd Dij[NSM * NSM];
    for (int i = 0; i < ns; ++i) {
        double Mi = g.MM[i] * 1.0e-3;
        for (int j = i; j < ns; ++j) {
            double Mj = g.MM[j] * 1.0e-3;
            cd Tc = i == g.i_e ? Tv : T;
            cd Om = su2_cross(g, i, j, Tc, true, rho_e) / SU2_PI;
            cd d = 7.1613e-25 * M * csqrt(T * (1.0 / Mi + 1.0 / Mj)) / (rho * Om);
            Dij[i * NSM + j] = d;
            Dij[j * NSM + i] = d;
        }
    }
    for (int i = 0; i < ns; ++i) {
        cd den = C(0.0);
        for (int j = 0; j < ns; ++j) if (j != i) den += X[j] / Dij[i * NSM + j];
        D[i] = (1.0 - X[i]) / den;
    }
}

// transport at node `node` of the current station (for the Taylor model)
HD inline void transport(const Gas& g, const cd* rs, cd T, cd Tv, int node, cd& mu,
                         cd& ktr, cd& kve, cd* D) {
    if (g.lib == LIB_MPP && g.use_taylor) {
        const TaylorTransport& t = g.tay;
        const int n = t.n, ns = g.ns;
        cd x[NSM + 2];
        for (int s = 0; s < ns; ++s) x[s] = rs[s];
        x[ns] = T; x[ns + 1] = Tv;
        cd out[3 + NSM];
        for (int k = 0; k < 3 + ns; ++k) {
            cd v = C(t.f0[k * n + node]);
            for (int j = 0; j < ns + 2; ++j)
                v += t.df[((size_t)k * (ns + 2) + j) * n + node] * (x[j] - t.base[j * n + node]);
            out[k] = v;
        }
        mu = out[0]; ktr = out[1]; kve = out[2];
        for (int s = 0; s < ns; ++s) D[s] = out[3 + s];
        return;
    }
    su2_transport(g.tr, rs, T, Tv, mu, ktr, kve, D);
}

}  // namespace pse
