// Host-side construction of the gas models from the generated tables.
#include "pse/gas.hpp"
#include "pse/tables.hpp"
#include <cstring>
#include <cmath>

namespace pse {

static void copy(double* d, const double* s, int n) { std::memcpy(d, s, sizeof(double) * n); }

Gas make_gas(int library, int transport, bool frozen, bool gy_bug) {
    Gas g;
    std::memset(&g, 0, sizeof(Gas));
    g.lib = library;
    g.ns = 7;
    g.nv = 12;
    g.i_e = 0;
    g.i_u = 7; g.i_v = 8; g.i_w = 9; g.i_T = 10; g.i_Tv = 11;
    g.transport = transport;
    g.frozen = frozen ? 1 : 0;
    g.gy_bug = gy_bug ? 1 : 0;
    for (int s = 0; s < 7; ++s) g.is_e[s] = s == 0;
    // SU2 data (also the transport fallback for Mutation++)
    copy(g.rot, tab::SU2_ROT, 7);
    copy(g.thetav, tab::SU2_THETAV, 7);
    copy(g.keq, tab::SU2_KEQ, 210);
    g.nr = tab::SU2_NR;
    std::memcpy(g.rxR, tab::SU2_RX_R, sizeof(int) * 3 * g.nr);
    std::memcpy(g.rxP, tab::SU2_RX_P, sizeof(int) * 3 * g.nr);
    std::memcpy(g.keqg, tab::SU2_KEQ_GROUP, sizeof(int) * g.nr);
    copy(g.arC, tab::SU2_ARRHENIUSCOEFFICIENT, g.nr);
    copy(g.arEta, tab::SU2_ARRHENIUSETA, g.nr);
    copy(g.arTh, tab::SU2_ARRHENIUSTHETA, g.nr);
    copy(g.tcfa, tab::SU2_TCF_A, g.nr);
    copy(g.tcfb, tab::SU2_TCF_B, g.nr);
    copy(g.tcba, tab::SU2_TCB_A, g.nr);
    copy(g.tcbb, tab::SU2_TCB_B, g.nr);
    SU2Tr& t = g.tr;
    t.ns = 7; t.i_e = 0; t.transport = transport; t.gy_bug = gy_bug ? 1 : 0;
    copy(t.MW, tab::SU2_MW, 7);
    copy(t.MM, tab::SU2_MM, 7);
    copy(t.rot, tab::SU2_ROT, 7);
    copy(t.thetav, tab::SU2_THETAV, 7);
    std::memcpy(t.nel, tab::SU2_NEL, sizeof(int) * 7);
    copy(t.elth, tab::SU2_ELTH, 7 * NLV);
    copy(t.elg, tab::SU2_ELG, 7 * NLV);
    for (int s = 0; s < 7; ++s) {
        t.Rs[s] = SU2_RU / t.MW[s];
        t.cvtr[s] = s == 0 ? 0.0 : (1.5 + 0.5 * t.rot[s]) * t.Rs[s];
    }
    copy(t.blot, tab::SU2_BLOTTNER, 21);
    copy(t.om11, tab::SU2_OM11, 196);
    copy(t.om22, tab::SU2_OM22, 196);
    t.cD1A = tab::SU2_D1_A; t.cC1A = tab::SU2_C1_A; t.cc1A = tab::SU2_C1_A_LOWER;
    t.cD2A = tab::SU2_D2_A; t.cC2A = tab::SU2_C2_A; t.cc2A = tab::SU2_C2_A_LOWER;
    t.cD1R = tab::SU2_D1_R; t.cC1R = tab::SU2_C1_R; t.cc1R = tab::SU2_C1_R_LOWER;
    t.cD2R = tab::SU2_D2_R; t.cC2R = tab::SU2_C2_R; t.cc2R = tab::SU2_C2_R_LOWER;
    t.sMuRef = tab::SU2_SUTH_MU_REF; t.sKRef = tab::SU2_SUTH_K_REF;
    t.sSm = tab::SU2_SUTH_SM; t.sSk = tab::SU2_SUTH_SK; t.sTref = tab::SU2_SUTH_TREF;
    g.rTmin = tab::SU2_RATE_T_MIN; g.rEps = tab::SU2_RATE_EPS; g.parkSig = tab::SU2_PARK_SIGMA;
    if (library == LIB_SU2) {
        g.RU = SU2_RU;
        copy(g.MW, tab::SU2_MW, 7);
        copy(g.MM, tab::SU2_MM, 7);
        copy(g.charge, tab::SU2_CHARGE, 7);
        std::memcpy(g.nel, tab::SU2_NEL, sizeof(int) * 7);
        copy(g.elth, tab::SU2_ELTH, 7 * NLV);
        copy(g.elg, tab::SU2_ELG, 7 * NLV);
        for (int s = 0; s < 7; ++s) {
            g.Rs[s] = g.RU / g.MW[s];
            g.hf[s] = tab::SU2_HF[s];
            g.ef[s] = g.hf[s];
            g.cvtr[s] = g.is_e[s] ? 0.0 : (1.5 + 0.5 * g.rot[s]) * g.Rs[s];
        }
    } else {
        g.RU = MPP_RU;
        copy(g.MW, tab::MPP_MW, 7);
        copy(g.charge, tab::MPP_CHARGE, 7);
        std::memcpy(g.nel, tab::MPP_NEL, sizeof(int) * 7);
        copy(g.elth, tab::MPP_ELTH, 7 * NLV);
        copy(g.elg, tab::MPP_ELG, 7 * NLV);
        copy(g.linear, tab::MPP_LINEAR, 7);
        copy(g.lnomt, tab::MPP_LNOMT, 7);
        copy(g.mthv, tab::MPP_THETAV, 7);
        copy(g.hF_K, tab::MPP_HF_K, 7);
        copy(g.lnqtmw, tab::MPP_LNQTMW, 7);
        for (int s = 0; s < 7; ++s) {
            g.Rs[s] = g.RU / g.MW[s];
            g.cvtr[s] = g.is_e[s] ? 0.0 : (1.5 + g.linear[s]) * g.Rs[s];
            g.ef[s] = g.hF_K[s] * g.Rs[s];
            g.hf[s] = g.ef[s];
        }
        g.mnr = tab::MPP_NR;
        copy(g.mnuR, tab::MPP_NUR, g.mnr * 7);
        copy(g.mnuP, tab::MPP_NUP, g.mnr * 7);
        copy(g.meff, tab::MPP_EFF, g.mnr * 7);
        copy(g.mA, tab::MPP_A, g.mnr);
        copy(g.mN, tab::MPP_N, g.mnr);
        copy(g.mTh, tab::MPP_TH, g.mnr);
        std::memcpy(g.mtb, tab::MPP_TB, sizeof(int) * g.mnr);
        std::memcpy(g.mkind, tab::MPP_KIND, sizeof(int) * g.mnr);
        g.nvib = tab::MPP_NVIB;
        g.nheavy = tab::MPP_NHEAVY;
        std::memcpy(g.vib_s, tab::MPP_VIB_S, sizeof(int) * g.nvib);
        std::memcpy(g.heavy, tab::MPP_HEAVY, sizeof(int) * g.nheavy);
        for (int v = 0; v < g.nvib; ++v) {
            for (int k = 0; k < g.nheavy; ++k) {
                g.vib_a[v * NSM + k] = tab::MPP_VIB_A[v * g.nheavy + k];
                g.vib_b[v * NSM + k] = tab::MPP_VIB_B[v * g.nheavy + k];
            }
            g.vib_omv[v] = tab::MPP_VIB_OMV[v];
        }
    }
    return g;
}

const char* species_name(const Gas& g, int s) {
    return g.lib == LIB_SU2 ? tab::SU2_NAMES[s] : tab::MPP_NAMES[s];
}
int species_index(const Gas& g, const char* name) {
    for (int s = 0; s < g.ns; ++s)
        if (std::strcmp(species_name(g, s), name) == 0) return s;
    return -1;
}

}  // namespace pse
