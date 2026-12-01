// C entry points used by the Python verification tests (tests/test_cpp_*.py).
#include "pse/gas.hpp"
#include <vector>

using namespace pse;

extern "C" {
// out per state: p, rE, rEve, a, mu, ktr, kve, D[7], w[7], Q, cp, h[7], cvve[7]
int pse_gas_eval(int lib, int trm, int frozen, int gy_bug, int n,
                 const double* rs_c, const double* T_c, const double* Tv_c,
                 double* out_c) {
    Gas g = make_gas(lib, trm, frozen != 0, gy_bug != 0);
    const cd* rsa = (const cd*)rs_c;
    const cd* Ta = (const cd*)T_c;
    const cd* Tva = (const cd*)Tv_c;
    cd* out = (cd*)out_c;
    const int ns = g.ns, stride = 7 + 7 + 7 + 3 + 7 + 7;
    for (int k = 0; k < n; ++k) {
        const cd* rs = rsa + k * ns;
        cd T = Ta[k], Tv = Tva[k];
        cd* o = out + (size_t)k * stride;
        o[0] = pressure(g, rs, T, Tv);
        energies(g, rs, T, Tv, o[1], o[2]);
        o[3] = sound_speed(g, rs, T, Tv);
        cd D[NSM];
        transport(g, rs, T, Tv, 0, o[4], o[5], o[6], D);
        for (int s = 0; s < ns; ++s) o[7 + s] = D[s];
        cd w[NSM];
        production_rates(g, rs, T, Tv, w);
        for (int s = 0; s < ns; ++s) o[14 + s] = w[s];
        o[21] = source_ve(g, rs, T, Tv, w);
        o[22] = cp_frozen(g, rs, T, Tv);
        for (int s = 0; s < ns; ++s) o[24 + s] = h_s(g, s, T, Tv);
        for (int s = 0; s < ns; ++s) o[31 + s] = cv_ve_s(g, s, Tv);
    }
    return stride;
}
}

#include "pse/flux.hpp"
extern "C" {
// q, qx, qy, qz: [nv][ny]; metric: [5][ny] (l, kap, a_s, a_n, dl_ds); J: [17][ny][nv][nv]
void pse_jacobians(int lib, int trm, int frozen, int gy_bug, int viscous, int diffusion,
                   int tne, int ny, const double* q, const double* qx, const double* qy,
                   const double* qz, const double* met, double* J) {
    Gas g = make_gas(lib, trm, frozen != 0, gy_bug != 0);
    Model md{viscous, diffusion, tne};
    const int nv = g.nv;
#pragma omp parallel for collapse(2)
    for (int j = 0; j < ny; ++j)
        for (int pt = 0; pt < 4 * nv; ++pt) {
            double a[NVM], b[NVM], c[NVM], d[NVM];
            for (int k = 0; k < nv; ++k) {
                a[k] = q[k * ny + j]; b[k] = qx[k * ny + j];
                c[k] = qy[k * ny + j]; d[k] = qz[k * ny + j];
            }
            MetricPt m{met[j], met[ny + j], met[2 * ny + j], met[3 * ny + j], met[4 * ny + j]};
            jacobian_task(g, md, a, b, c, d, m, j, ny, pt, J);
        }
}
}

#include "pse/baseflow.hpp"
#include <cstring>
extern "C" {
// cone edge state for verification: out = [M_e, T_e, p_e]
void pse_cone_edge(double mach, double alt_ft, double theta_deg, double* out) {
    Freestream f = us1976_freestream(mach, alt_ft);
    EdgeState e = cone_edge(mach, theta_deg * PI / 180.0, f.T, f.p);
    out[0] = e.M_e; out[1] = e.T_e; out[2] = e.p_e;
}
// similarity base flow; q_out [nx][nv][ny], y_out [ny], edge_out [nx][4] (u_e, T_e, d99, Re_x)
int pse_similarity(int lib, int trm, int nx, const double* x, double Me, double Te, double pe,
                   const double* Y, double Tw, int cone, double theta_c, int ny,
                   double* q_out, double* y_out, double* edge_out) {
    Gas g = make_gas(lib, trm, false, false);
    SimilarityOptions o;
    o.Tw = Tw; o.cone = cone != 0; o.theta_c = theta_c; o.ny = ny;
    BaseFlow b = similarity_baseflow(g, Vec(x, x + nx), Me, Te, pe, Vec(Y, Y + g.ns), o);
    std::memcpy(q_out, b.q.data(), sizeof(double) * b.q.size());
    std::memcpy(y_out, b.grid.y.data(), sizeof(double) * ny);
    for (int i = 0; i < nx; ++i) {
        edge_out[i * 4] = b.edge["u_e"][i]; edge_out[i * 4 + 1] = b.edge["T_e"][i];
        edge_out[i * 4 + 2] = b.edge["delta99"][i]; edge_out[i * 4 + 3] = b.edge["Re_x"][i];
    }
    return 0;
}
}

#include "pse/solver.hpp"
extern "C" {
// similarity base flow + LPSE march of nf planar modes; outputs [nf][nst]
int pse_cpp_march(int lib, int trm, int nx, const double* x, double Me, double Te, double pe,
                  const double* Y, double Tw, double theta_c, int ny, int nf, const double* f,
                  int i1, int alpha_iter, int lst_only, double* alpha_out, double* N_out,
                  int* len_out) {
    Gas g = make_gas(lib, trm, false, false);
    SimilarityOptions o;
    o.Tw = Tw; o.cone = true; o.theta_c = theta_c; o.ny = ny;
    BaseFlow b = similarity_baseflow(g, Vec(x, x + nx), Me, Te, pe, Vec(Y, Y + g.ns), o);
    PSEOptions po;
    po.alpha_iter = alpha_iter;
    Solver s(b, Model{1, 1, 1}, WallBC(), po, 8);
    s.build_store();
    std::vector<Mode> modes(nf);
    for (int k = 0; k < nf; ++k) modes[k].f_hz = f[k];
    std::vector<PSEResult> r;
    if (lst_only)
        for (auto& m : modes) r.push_back(s.lst_track(m, 0, i1));
    else
        r = s.march(modes, 0, i1);
    int nst = i1 + 1;
    for (int k = 0; k < nf; ++k) {
        len_out[k] = (int)r[k].x.size();
        for (int i = 0; i < len_out[k]; ++i) {
            alpha_out[2 * (k * nst + i)] = r[k].alpha[i].real();
            alpha_out[2 * (k * nst + i) + 1] = r[k].alpha[i].imag();
            N_out[k * nst + i] = r[k].N[i];
        }
    }
    return 0;
}
}

#include "pse/npse.hpp"
extern "C" {
// NPSE on the similarity base flow, planar (1,0) seed; out per station:
// [alpha_r, alpha_i, u_max] for modes (1,0), (2,0), (0,0)
int pse_cpp_npse(int nx, const double* x, double Me, double Te, double pe, const double* Y,
                 double Tw, double theta_c, int ny, double f, double A, int M, int i1,
                 double* out) {
    Gas g = make_gas(0, 0, false, false);
    SimilarityOptions o;
    o.Tw = Tw; o.cone = true; o.theta_c = theta_c; o.ny = ny;
    BaseFlow b = similarity_baseflow(g, Vec(x, x + nx), Me, Te, pe, Vec(Y, Y + g.ns), o);
    PSEOptions po;
    Solver s(b, Model{1, 1, 1}, WallBC(), po, 8);
    s.build_store();
    NPSEOptions no;
    no.M = M;
    NPSESolver ns(s, no);
    NPSEResult r = ns.march(f, 0.0, -1, {{{1, 0}, A}}, 0, i1);
    MN mm[3] = {{1, 0}, {2, 0}, {0, 0}};
    for (size_t i = 0; i < r.x.size(); ++i)
        for (int k = 0; k < 3; ++k) {
            out[(i * 3 + k) * 3] = r.alpha[mm[k]][i].real();
            out[(i * 3 + k) * 3 + 1] = r.alpha[mm[k]][i].imag();
            out[(i * 3 + k) * 3 + 2] = r.u_max[mm[k]][i];
        }
    return (int)r.x.size();
}
}

#include "pse/su2.hpp"
extern "C" {
// SU2 base flow (defaults of su2_baseflow); q_out [nx][nv][ny], geo_out [nx][5]
// (xw, yw, nx, ny, kappa), grid_out [y_max, y_half]
int pse_cpp_su2(const char* sol, const char* mesh, int nx, const double* x, int ny, double s0,
                double y_max, double y_half, int smooth, double* q_out, double* geo_out,
                double* grid_out) {
    try {
        Gas g = make_gas(0, 0, false, false);
        SU2Options o;
        o.ny = ny; o.s0 = s0; o.y_max = y_max; o.y_half = y_half; o.smooth = smooth;
        BaseFlow b = su2_baseflow(g, {sol}, Vec(x, x + nx), mesh ? mesh : "", o);
        std::memcpy(q_out, b.q.data(), sizeof(double) * b.q.size());
        for (int i = 0; i < nx; ++i) {
            geo_out[i * 5] = b.geo.xw[i]; geo_out[i * 5 + 1] = b.geo.yw[i];
            geo_out[i * 5 + 2] = b.geo.nx[i]; geo_out[i * 5 + 3] = b.geo.ny[i];
            geo_out[i * 5 + 4] = b.geo.kappa[i];
        }
        grid_out[0] = b.grid.y_max; grid_out[1] = b.grid.y_half;
        return 0;
    } catch (std::exception& e) {
        fprintf(stderr, "%s\n", e.what());
        return -1;
    }
}
}
extern "C" int pse_cpp_delaunay(int n, const double* x, const double* y, int* tri_out) {
    Delaunay2 d;
    d.build(Vec(x, x + n), Vec(y, y + n));
    std::memcpy(tri_out, d.tv.data(), sizeof(int) * d.tv.size());
    return d.ntri();
}
