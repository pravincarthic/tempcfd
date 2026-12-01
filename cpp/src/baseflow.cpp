#include "pse/baseflow.hpp"
#include <cmath>
#include <stdexcept>
#include <algorithm>

namespace pse {

// =========================================================== atmosphere
static const double R_UNIV = 8.31446261815324, G0 = 9.80665, R_EARTH = 6356766.0,
                    M_AIR = 0.0289644, FT_TO_M = 0.3048;

Freestream us1976_freestream(double mach, double z_ft) {
    static const double HB[8] = {0.0, 11e3, 20e3, 32e3, 47e3, 51e3, 71e3, 84852.02};
    static const double LB[8] = {-6.5e-3, 0.0, 1e-3, 2.8e-3, 0.0, -2.8e-3, -2e-3, 0.0};
    double TB[8], PB[8];
    TB[0] = 288.15; PB[0] = 101325.0;
    for (int i = 0; i < 7; ++i) {
        double dh = HB[i + 1] - HB[i];
        TB[i + 1] = TB[i] + LB[i] * dh;
        if (LB[i] == 0.0) PB[i + 1] = PB[i] * std::exp(-G0 * M_AIR * dh / (R_UNIV * TB[i]));
        else PB[i + 1] = PB[i] * std::pow(TB[i] / TB[i + 1], G0 * M_AIR / (R_UNIV * LB[i]));
    }
    double z = z_ft * FT_TO_M;
    double h = R_EARTH * z / (R_EARTH + z);
    if (h > HB[7]) throw std::runtime_error("US1976 limited to 86 km");
    int i = (int)(std::upper_bound(HB, HB + 8, h) - HB) - 1;
    i = std::min(std::max(i, 0), 6);
    double dh = h - HB[i], T = TB[i] + LB[i] * dh, p;
    if (LB[i] == 0.0) p = PB[i] * std::exp(-G0 * M_AIR * dh / (R_UNIV * TB[i]));
    else p = PB[i] * std::pow(TB[i] / T, G0 * M_AIR / (R_UNIV * LB[i]));
    double R = R_UNIV / M_AIR;
    Freestream f;
    f.z = z; f.T = T; f.p = p; f.rho = p / (R * T);
    f.a = std::sqrt(1.4 * R * T);
    f.mu = 1.458e-6 * std::pow(T, 1.5) / (T + 110.4);
    f.U = mach * f.a;
    f.Re_unit = f.rho * f.U / f.mu;
    return f;
}

void oblique_shock(double M1, double theta, double gm, double& beta, double& M2,
                   double& pr, double& rr, double& Tr) {
    auto f = [&](double b) {
        return (2.0 / std::tan(b) * (M1 * M1 * std::sin(b) * std::sin(b) - 1.0) /
                (M1 * M1 * (gm + std::cos(2 * b)) + 2.0)) - std::tan(theta);
    };
    double bmin = std::asin(1.0 / M1) + 1e-9, bmax = PI / 2 - 1e-9;
    Vec bs = linspace(bmin, bmax, 4000);
    int k = -1;
    double prev = f(bs[0]);
    for (int i = 0; i + 1 < 4000; ++i) {
        double nxt = f(bs[i + 1]);
        if ((prev > 0) != (nxt > 0) || prev == 0) { k = i; break; }
        prev = nxt;
    }
    if (k < 0) throw std::runtime_error("detached shock");
    beta = brent(f, bs[k], bs[k + 1]);
    double Mn1 = M1 * std::sin(beta);
    pr = (2 * gm * Mn1 * Mn1 - (gm - 1)) / (gm + 1);
    rr = (gm + 1) * Mn1 * Mn1 / ((gm - 1) * Mn1 * Mn1 + 2);
    Tr = pr / rr;
    double Mn2 = std::sqrt(((gm - 1) * Mn1 * Mn1 + 2) / (2 * gm * Mn1 * Mn1 - (gm - 1)));
    M2 = Mn2 / std::sin(beta - theta);
}

EdgeState wedge_edge(double M1, double theta, double T1, double p1, double gm) {
    double b, M2, pr, rr, Tr;
    oblique_shock(M1, theta, gm, b, M2, pr, rr, Tr);
    return EdgeState{M2, T1 * Tr, p1 * pr};
}

EdgeState cone_edge(double M1, double theta_c, double T1, double p1, double gm) {
    auto surface = [&](double beta, bool& found, double& tc, Vec& yend) {
        double theta = std::atan(2.0 / std::tan(beta) * (M1 * M1 * std::sin(beta) * std::sin(beta) - 1) /
                                 (M1 * M1 * (gm + std::cos(2 * beta)) + 2));
        double Mn1 = M1 * std::sin(beta);
        double Mn2 = std::sqrt(((gm - 1) * Mn1 * Mn1 + 2) / (2 * gm * Mn1 * Mn1 - (gm - 1)));
        double M2 = Mn2 / std::sin(beta - theta);
        double V = 1.0 / std::sqrt(2.0 / ((gm - 1) * M2 * M2) + 1.0);
        Vec y0 = {V * std::cos(beta - theta), -V * std::sin(beta - theta)};
        auto rhs = [&](double t, const double* y, double* d) {
            double vr = y[0], vt = y[1];
            double num = vr * vt * vt - (gm - 1) / 2 * (1 - vr * vr - vt * vt) * (2 * vr + vt / std::tan(t));
            double den = (gm - 1) / 2 * (1 - vr * vr - vt * vt) - vt * vt;
            d[0] = vt;
            d[1] = num / den;
        };
        OdeResult r = rk45(rhs, beta, 1e-6, y0, 1e-10, 1e-12,
                           [](double, const double* y) { return y[1]; }, 1);
        found = r.event;
        tc = r.t_event;
        yend = r.y_end;
    };
    double lo = std::asin(1.0 / M1) + 1e-6, hi = PI / 2 - 1e-4;
    auto g = [&](double b) {
        bool found; double tc; Vec y;
        surface(b, found, tc, y);
        return (found ? tc : PI / 2) - theta_c;
    };
    Vec bs = linspace(lo + 1e-6, hi, 200);
    Vec vals(200);
    for (int i = 0; i < 200; ++i) {
        double v;
        try { v = g(bs[i]); } catch (...) { v = NAN; }
        vals[i] = v;
    }
    int k = -1;
    for (int i = 0; i + 1 < 200; ++i) {
        if (!std::isfinite(vals[i]) || !std::isfinite(vals[i + 1])) continue;
        double s0 = (vals[i] > 0) - (vals[i] < 0), s1 = (vals[i + 1] > 0) - (vals[i + 1] < 0);
        if (s0 != s1) { k = i; break; }
    }
    if (k < 0) throw std::runtime_error("no cone solution");
    double beta = brent(g, bs[k], bs[k + 1], 1e-12);
    bool found; double tc; Vec y;
    surface(beta, found, tc, y);
    double Vc = std::hypot(y[0], y[1]);
    double Mc = std::sqrt(2.0 / ((gm - 1) * (1.0 / (Vc * Vc) - 1.0)));
    double theta_s = std::atan(2.0 / std::tan(beta) * (M1 * M1 * std::sin(beta) * std::sin(beta) - 1) /
                               (M1 * M1 * (gm + std::cos(2 * beta)) + 2));
    double b2, M2, pr, rr, Tr;
    oblique_shock(M1, theta_s, gm, b2, M2, pr, rr, Tr);
    double f = (1 + (gm - 1) / 2 * M2 * M2) / (1 + (gm - 1) / 2 * Mc * Mc);
    return EdgeState{Mc, T1 * Tr * f, p1 * pr * std::pow(f, gm / (gm - 1))};
}

// ============================================================ geometry
WallGeometry WallGeometry::straight(const Vec& s, double angle, bool axisym) {
    WallGeometry w;
    w.s = s;
    size_t n = s.size();
    double ca = std::cos(angle), sa = std::sin(angle);
    w.xw.resize(n); w.yw.resize(n);
    w.nx.assign(n, -sa); w.ny.assign(n, ca); w.kappa.assign(n, 0.0);
    for (size_t i = 0; i < n; ++i) { w.xw[i] = s[i] * ca; w.yw[i] = s[i] * sa; }
    w.axisymmetric = axisym;
    return w;
}

void WallGeometry::metric(int i, const Vec& y, std::vector<MetricPt>& m, Vec& r) const {
    const size_t ny = y.size();
    m.resize(ny);
    r.clear();
    double k = kappa[i];
    double dk = s.size() > 1 ? gradient(kappa, s)[i] : 0.0;
    double drw = 0, dnr = 0;
    if (axisymmetric && s.size() > 1) { drw = gradient(yw, s)[i]; dnr = gradient(this->ny, s)[i]; }
    if (axisymmetric) r.resize(ny);
    for (size_t j = 0; j < ny; ++j) {
        double h = 1.0 + k * y[j], l = 1.0 / h;
        MetricPt p{l, k * l, 0.0, 0.0, -l * l * dk * y[j]};
        if (axisymmetric) {
            double rr = std::max(yw[i] + y[j] * this->ny[i], 1e-12);
            double r_s = drw + y[j] * dnr;
            p.a_s = l * r_s / rr;
            p.a_n = this->ny[i] / rr;
            r[j] = rr;
        }
        m[j] = p;
    }
}

// =========================================================== base flow
void BaseFlow::derivatives() {
    qy.assign(q.size(), 0.0);
    qx.assign(q.size(), 0.0);
    qz.assign(q.size(), 0.0);
    for (int i = 0; i < nx; ++i)
        for (int v = 0; v < nv; ++v) {
            const double* f = &q[((size_t)i * nv + v) * ny];
            double* d = &qy[((size_t)i * nv + v) * ny];
            for (int j = 0; j < ny; ++j) {
                double s = 0.0;
                for (int k = std::max(0, j - 4); k <= std::min(ny - 1, j + 4); ++k) s += grid.d1(j, k) * f[k];
                d[j] = s;
            }
        }
    if (nx > 2) {
        for (int i = 0; i < nx; ++i) {
            int j = std::min(std::max(i, 1), nx - 2);
            double xm = x[j - 1], x0 = x[j], xp = x[j + 1], xi = x[i];
            double cm = (2 * xi - x0 - xp) / ((xm - x0) * (xm - xp));
            double c0 = (2 * xi - xm - xp) / ((x0 - xm) * (x0 - xp));
            double cp = (2 * xi - xm - x0) / ((xp - xm) * (xp - x0));
            for (size_t e = 0; e < (size_t)nv * ny; ++e)
                qx[(size_t)i * nv * ny + e] = cm * q[(size_t)(j - 1) * nv * ny + e] +
                                               c0 * q[(size_t)j * nv * ny + e] +
                                               cp * q[(size_t)(j + 1) * nv * ny + e];
        }
    } else if (nx == 2) {
        for (size_t e = 0; e < (size_t)nv * ny; ++e) {
            double d = (q[(size_t)nv * ny + e] - q[e]) / (x[1] - x[0]);
            qx[e] = d;
            qx[(size_t)nv * ny + e] = d;
        }
    }
}

void BaseFlow::smooth(int n_pass) {
    for (int p = 0; p < n_pass; ++p) {
        std::vector<double> o = q;
        for (int i = 0; i < nx; ++i)
            for (int v = 0; v < nv; ++v)
                for (int j = 1; j < ny - 1; ++j)
                    o[((size_t)i * nv + v) * ny + j] =
                        0.25 * (at(i, v, j - 1) + 2 * at(i, v, j) + at(i, v, j + 1));
        q.swap(o);
    }
    finish();
}

static void state_cd(const Gas& g, const BaseFlow& b, int i, int j, cd* rs, cd& T, cd& Tv) {
    for (int s = 0; s < g.ns; ++s) rs[s] = C(b.at(i, s, j));
    T = C(b.at(i, g.i_T, j));
    Tv = C(b.at(i, g.i_Tv, j));
}

void BaseFlow::edge_quantities() {
    const char* keys[] = {"u_e", "T_e", "Tv_e", "rho_e", "p_e", "mu_e", "a_e", "M_e",
                          "delta99", "delta_star", "theta", "Re_dstar", "Re_x",
                          "delta_ll", "T_w", "Tv_w", "p_w", "y_edge"};
    for (auto k : keys) edge[k].assign(nx, 0.0);
    const Vec& y = grid.y;
    const Gas& g = gas;
    for (int i = 0; i < nx; ++i) {
        Vec u(ny), rho(ny);
        for (int j = 0; j < ny; ++j) {
            u[j] = at(i, g.i_u, j);
            double r = 0.0;
            for (int s = 0; s < g.ns; ++s) r += at(i, s, j);
            rho[j] = r;
        }
        int top = std::max((int)(0.8 * ny), 3);
        double ue = *std::max_element(u.begin(), u.begin() + std::min(top, ny));
        int k99 = 0;
        for (int j = 0; j < ny; ++j) if (u[j] >= 0.99 * ue) { k99 = j; break; }
        k99 = std::max(k99, 2);
        Vec uu(u.begin(), u.begin() + k99 + 1), yy(y.begin(), y.begin() + k99 + 1);
        double d99 = interp(0.99 * ue, uu, yy);
        int ke = (int)(std::lower_bound(y.begin(), y.end(), 1.5 * d99) - y.begin());
        ke = std::min(ke, ny - 1);
        double rhoe = rho[ke], ue_e = u[ke];
        Vec f1(ke + 1), f2(ke + 1);
        for (int j = 0; j <= ke; ++j) {
            f1[j] = 1.0 - rho[j] * u[j] / (rhoe * ue_e);
            f2[j] = rho[j] * u[j] / (rhoe * ue_e) * (1.0 - u[j] / ue_e);
        }
        double ds = trapz(f1.data(), y.data(), ke + 1), tt = trapz(f2.data(), y.data(), ke + 1);
        cd rs[NSM], T, Tv;
        state_cd(g, *this, i, ke, rs, T, Tv);
        cd mu, kt, kv, D[NSM];
        transport(g, rs, T, Tv, ke, mu, kt, kv, D);
        double mue = mu.r;
        double ae = sound_speed(g, rs, T, Tv).r;
        edge["u_e"][i] = ue_e; edge["T_e"][i] = T.r; edge["rho_e"][i] = rhoe;
        edge["Tv_e"][i] = Tv.r;
        edge["p_e"][i] = pressure(g, rs, T, Tv).r;
        cd rw[NSM], Tw, Tvw;
        state_cd(g, *this, i, 0, rw, Tw, Tvw);
        edge["p_w"][i] = pressure(g, rw, Tw, Tvw).r;
        edge["mu_e"][i] = mue; edge["a_e"][i] = ae; edge["M_e"][i] = ue_e / ae;
        edge["delta99"][i] = d99; edge["delta_star"][i] = ds; edge["theta"][i] = tt;
        edge["Re_dstar"][i] = rhoe * ue_e * ds / mue;
        double xx = std::max(x[i], 1e-12);
        edge["Re_x"][i] = rhoe * ue_e * xx / mue;
        edge["delta_ll"][i] = std::sqrt(mue * xx / (rhoe * ue_e));
        edge["T_w"][i] = Tw.r; edge["Tv_w"][i] = Tvw.r;
        edge["y_edge"][i] = y[ke];
    }
}

void BaseFlow::finish() {
    derivatives();
    edge_quantities();
}

double BaseFlow::second_mode_frequency(int i) const {
    return edge.at("u_e")[i] / (2.0 * std::max(edge.at("delta99")[i], 1e-12));
}

// ============================================================ thermo inv
double T_from_h(const Gas& g, const double* Y, double h_target, double T0) {
    double T = T0;
    for (int it = 0; it < 80; ++it) {
        cd Tc = C(T, 1e-30);
        cd hc = C(0.0);
        for (int s = 0; s < g.ns; ++s) hc += Y[s] * h_s(g, s, Tc, Tc);
        double h = hc.r, cp = hc.i / 1e-30;
        double dT = (h_target - h) / std::max(cp, 1.0);
        T = std::min(std::max(T + std::min(std::max(dT, -0.4 * T), 0.4 * T), 30.0), 6.0e4);
        if (std::fabs(dT) < 1e-10) break;
    }
    return T;
}

void temperatures(const Gas& g, const double* rs, double rE_int, double rEve, double& T, double& Tv) {
    cd r[NSM];
    double rf = 0.0, cvt = 0.0;
    for (int s = 0; s < g.ns; ++s) { r[s] = C(rs[s]); rf += rs[s] * g.ef[s]; cvt += rs[s] * g.cvtr[s]; }
    T = (rE_int - rEve - rf) / cvt;
    Tv = std::min(std::max(T, 50.0), 8.0e4);
    for (int it = 0; it < 100; ++it) {
        cd e, ev;
        energies(g, r, C(T), C(Tv), e, ev);
        double f = ev.r - rEve;
        double df = cv_ve(g, r, C(Tv)).r;
        double dT = -f / std::max(df, 1e-12);
        Tv = std::min(std::max(Tv + std::min(std::max(dT, -0.3 * Tv), 0.3 * Tv), 50.0), 8.0e4);
        if (std::fabs(dT) / Tv < 1e-13) break;
    }
}

// ========================================================== similarity
namespace {
struct SimProps {
    const Gas* g;
    Vec Yc;
    double He, ue, pe, Rmix, rho_e, mue, Te;
    void props(double gg, double fp, double& T, double& rho, double& C_, double& Pr) const {
        double h = gg * He - 0.5 * ue * ue * fp * fp;
        T = T_from_h(*g, Yc.data(), h, Te);
        rho = pe / (Rmix * T);
        cd rs[NSM];
        for (int s = 0; s < g->ns; ++s) rs[s] = C(Yc[s] * rho);
        cd mu, kt, kv, D[NSM];
        transport(*g, rs, C(T), C(T), 0, mu, kt, kv, D);
        double cp = cp_frozen(*g, rs, C(T), C(T)).r;
        Pr = mu.r * cp / (kt.r + kv.r);
        C_ = rho * mu.r / (rho_e * mue);
    }
    void rhs(const double* y, double* d) const {
        double f = y[0], fp = y[1], Cfpp = y[2], gg = y[3], y5 = y[4];
        double T, rho, C_, Pr;
        props(gg, fp, T, rho, C_, Pr);
        double fpp = Cfpp / C_;
        double gp = (Pr / C_) * (y5 - C_ * (1.0 - 1.0 / Pr) * (ue * ue / He) * fp * fpp);
        d[0] = fp; d[1] = fpp; d[2] = -f * fpp; d[3] = gp; d[4] = -f * gp;
    }
};
}  // namespace

BaseFlow similarity_baseflow(const Gas& gas, const Vec& x, double Me, double Te, double pe,
                             const Vec& Y, const SimilarityOptions& o) {
    const int ns = gas.ns;
    SimProps P;
    P.g = &gas;
    P.Yc.resize(ns);
    double tot = 0.0;
    for (int s = 0; s < ns; ++s) tot += std::max(Y[s], 0.0);
    for (int s = 0; s < ns; ++s) P.Yc[s] = std::max(std::max(Y[s], 0.0) / tot, 1e-10);
    tot = 0.0;
    for (int s = 0; s < ns; ++s) tot += P.Yc[s];
    for (int s = 0; s < ns; ++s) P.Yc[s] /= tot;
    double Rmix = 0.0;
    for (int s = 0; s < ns; ++s) Rmix += P.Yc[s] * gas.Rs[s];
    double rho_e = pe / (Rmix * Te);
    cd rse[NSM];
    for (int s = 0; s < ns; ++s) rse[s] = C(P.Yc[s] * rho_e);
    double ae = sound_speed(gas, rse, C(Te), C(Te)).r;
    double ue = Me * ae;
    double he = 0.0;
    for (int s = 0; s < ns; ++s) he += P.Yc[s] * h_s(gas, s, C(Te), C(Te)).r;
    double He = he + 0.5 * ue * ue;
    cd mu, kt, kv, D[NSM];
    transport(gas, rse, C(Te), C(Te), 0, mu, kt, kv, D);
    P.He = He; P.ue = ue; P.pe = pe; P.Rmix = Rmix; P.rho_e = rho_e; P.mue = mu.r; P.Te = Te;
    double gw = 0.0;
    if (!o.adiabatic) {
        for (int s = 0; s < ns; ++s) gw += P.Yc[s] * h_s(gas, s, C(o.Tw), C(o.Tw)).r;
        gw /= He;
    }
    // Hermite-Simpson collocation on a 4x refined mesh, damped Newton
    const int ref = 4, N = (o.n_eta - 1) * ref + 1, NV5 = 5;
    Vec eta = linspace(0.0, o.eta_max, N);
    std::vector<double> Ysol((size_t)N * NV5);
    double g0 = o.adiabatic ? 1.0 : gw;
    for (int i = 0; i < N; ++i) {
        double e = eta[i];
        double* yi = &Ysol[(size_t)i * NV5];
        yi[0] = e - (1.0 - std::exp(-e));
        yi[1] = 1.0 - std::exp(-e);
        yi[2] = 0.47 * std::exp(-e);
        yi[3] = g0 + (1.0 - g0) * (1.0 - std::exp(-e));
        yi[4] = 0.0;
    }
    const int nU = N * NV5;
    auto residual = [&](const std::vector<double>& Yv, std::vector<double>& R,
                        std::vector<double>* fcache) {
        std::vector<double> F((size_t)N * NV5);
        for (int i = 0; i < N; ++i) P.rhs(&Yv[(size_t)i * NV5], &F[(size_t)i * NV5]);
        if (fcache) *fcache = F;
        R.assign(nU, 0.0);
        R[0] = Yv[0];
        R[1] = Yv[1];
        R[2] = o.adiabatic ? Yv[4] : Yv[3] - gw;
        for (int i = 0; i + 1 < N; ++i) {
            double h = eta[i + 1] - eta[i];
            const double *ya = &Yv[(size_t)i * NV5], *yb = &Yv[(size_t)(i + 1) * NV5];
            const double *fa = &F[(size_t)i * NV5], *fb = &F[(size_t)(i + 1) * NV5];
            double ym[5], fm[5];
            for (int k = 0; k < 5; ++k) ym[k] = 0.5 * (ya[k] + yb[k]) + h / 8.0 * (fa[k] - fb[k]);
            P.rhs(ym, fm);
            for (int k = 0; k < 5; ++k)
                R[3 + (size_t)i * NV5 + k] = yb[k] - ya[k] - h / 6.0 * (fa[k] + 4.0 * fm[k] + fb[k]);
        }
        R[nU - 2] = Yv[(size_t)(N - 1) * NV5 + 1] - 1.0;
        R[nU - 1] = Yv[(size_t)(N - 1) * NV5 + 3] - 1.0;
    };
    std::vector<double> R, R2;
    for (int it = 0; it < 60; ++it) {
        residual(Ysol, R, nullptr);
        double rn = 0.0;
        for (double v : R) rn = std::max(rn, std::fabs(v));
        if (rn < 1e-11) break;
        // banded Jacobian by finite differences, columns coloured by node parity
        BandLU lu;
        lu.init(nU, 2 * NV5 + 3, 2 * NV5 + 3);
        for (int color = 0; color < 3; ++color)
            for (int k = 0; k < NV5; ++k) {
                std::vector<double> Yp = Ysol;
                std::vector<double> hk(N, 0.0);
                for (int i = color; i < N; i += 3) {
                    double hh = 1e-7 * std::max(std::fabs(Ysol[(size_t)i * NV5 + k]), 1.0);
                    Yp[(size_t)i * NV5 + k] += hh;
                    hk[i] = hh;
                }
                residual(Yp, R2, nullptr);
                for (int i = color; i < N; i += 3) {
                    int col = i * NV5 + k;
                    int r0 = std::max(0, col - (2 * NV5 + 3)), r1 = std::min(nU - 1, col + 2 * NV5 + 3);
                    for (int r = r0; r <= r1; ++r) {
                        // row r belongs to interval (r-3)/5: nodes i-1..i+1 only
                        int iv = (r - 3) / NV5;
                        bool mine = (r < 3) ? (i == 0) : (r >= nU - 2 ? (i == N - 1)
                                                                       : (iv == i || iv == i - 1));
                        if (!mine) continue;
                        double d = (R2[r] - R[r]) / hk[i];
                        if (d != 0.0) lu.at(r, col) += d;
                    }
                }
            }
        if (lu.factor()) throw std::runtime_error("similarity Newton: singular");
        std::vector<double> dY(R);
        for (double& v : dY) v = -v;
        lu.solve(dY.data());
        double lam = 1.0;
        for (int ls = 0; ls < 20; ++ls) {
            std::vector<double> Yt = Ysol;
            for (int e = 0; e < nU; ++e) Yt[e] += lam * dY[e];
            residual(Yt, R2, nullptr);
            double r2 = 0.0;
            for (double v : R2) r2 = std::max(r2, std::fabs(v));
            if (r2 < rn || lam < 1e-3) { Ysol = Yt; break; }
            lam *= 0.5;
        }
    }
    // profile on the eta grid
    const int n = o.n_eta;
    Vec eg(n), f(n), fp(n), gg(n), T(n), rho(n);
    for (int i = 0; i < n; ++i) {
        const double* yi = &Ysol[(size_t)i * ref * NV5];
        eg[i] = eta[(size_t)i * ref];
        f[i] = yi[0]; fp[i] = yi[1]; gg[i] = yi[3];
        double C_, Pr;
        P.props(gg[i], fp[i], T[i], rho[i], C_, Pr);
    }
    // stations
    const double mue = P.mue;
    const int j = o.cone ? 1 : 0;
    const double st = o.cone ? std::sin(o.theta_c) : 1.0;
    Vec inv_rho(n);
    for (int i = 0; i < n; ++i) inv_rho[i] = rho_e / rho[i];
    Vec Ieta = cumtrapz0(inv_rho, eg);
    const int nx = (int)x.size();
    std::vector<Vec> yof(nx);
    Vec rr(nx), xll(nx);
    for (int i = 0; i < nx; ++i) {
        double r = o.cone ? std::max(x[i] * st, 1e-12) : 1.0;
        double xi_ll = rho_e * mue * ue * std::pow(r, 2 * j) * x[i] / (o.cone ? 3.0 : 1.0);
        double scale = std::sqrt(2.0 * xi_ll) / (ue * std::pow(r, j) * rho_e);
        yof[i].resize(n);
        for (int k = 0; k < n; ++k) yof[i][k] = scale * Ieta[k];
        rr[i] = r; xll[i] = xi_ll;
    }
    double d99_last = interp(0.99, fp, yof[nx - 1]);
    double y_max = o.y_max > 0 ? o.y_max : 12.0 * d99_last;
    double y_half = o.y_half > 0 ? o.y_half : d99_last;
    BaseFlow bf;
    bf.gas = gas;
    bf.x = x;
    bf.grid.build(o.ny, y_max, std::min(y_half, 0.45 * y_max));
    bf.nx = nx; bf.ny = o.ny; bf.nv = gas.nv;
    bf.q.assign((size_t)nx * gas.nv * o.ny, 0.0);
    const Vec& yg = bf.grid.y;
    BSpline sf, sfp;
    sf.interpolate(eg, f, 5);
    sfp.interpolate(eg, fp, 5);
    for (int i = 0; i < nx; ++i) {
        const Vec& yy = yof[i];
        BSpline sT, su, sr, se;
        sT.interpolate(yy, T, 5);
        su.interpolate(yy, fp, 5);
        sr.interpolate(yy, rho, 5);
        se.interpolate(yy, eg, 5);
        double ytop = yy[n - 1];
        double slope = (eg[n - 1] - eg[n - 2]) / std::max(yy[n - 1] - yy[n - 2], 1e-30);
        for (int k = 0; k < o.ny; ++k) {
            double yv = yg[k];
            bool in = yv <= ytop;
            double yc = std::min(yv, ytop);
            double Tk = in ? sT(yc) : T[n - 1];
            double uk = ue * (in ? su(yc) : 1.0);
            double rk = in ? sr(yc) : rho[n - 1];
            for (int s = 0; s < ns; ++s) bf.at(i, s, k) = P.Yc[s] * rk;
            bf.at(i, gas.i_u, k) = uk;
            bf.at(i, gas.i_T, k) = Tk;
            bf.at(i, gas.i_Tv, k) = Tk;
            double ek = in ? se(yc) : eg[n - 1] + (yv - ytop) * slope;
            double ec = std::min(ek, eg[n - 1]);
            double fk = ek <= eg[n - 1] ? sf(ec) : f[n - 1] + (ek - eg[n - 1]);
            double fpk = ek <= eg[n - 1] ? sfp(ec) : 1.0;
            double rho_k = 0.0;
            for (int s = 0; s < ns; ++s) rho_k += bf.at(i, s, k);
            bf.at(i, gas.i_v, k) = (rho_e * mue * ue * std::pow(rr[i], j) / std::sqrt(2.0 * xll[i])) *
                                   (ek * fpk - fk) / rho_k;
        }
    }
    bf.geo = WallGeometry::straight(x, o.cone && o.axisymmetric_metric ? o.theta_c : 0.0,
                                    o.cone && o.axisymmetric_metric);
    bf.finish();
    return bf;
}

}  // namespace pse
