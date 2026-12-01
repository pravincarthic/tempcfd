// Nonlinear PSE driver: nonlinear flux residuals on a padded (t, z) grid
// (host, OpenMP), forced linear solves of every harmonic in one batched
// kernel call.
#include "pse/npse.hpp"
#include "pse/kernels_api.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace pse {

static std::vector<double> bdf(const std::vector<double>& xs, int order) {
    std::vector<double> x(xs.end() - (order + 1), xs.end());
    int n = (int)x.size();
    std::vector<double> c(n, 0.0);
    double x0 = x[n - 1];
    for (int j = 0; j < n; ++j) {
        double num = 0.0;
        for (int m = 0; m < n; ++m) {
            if (m == j) continue;
            double prod = 1.0 / (x[j] - x[m]);
            for (int k = 0; k < n; ++k)
                if (k != j && k != m) prod *= (x0 - x[k]) / (x[j] - x[k]);
            num += prod;
        }
        c[j] = num;
    }
    return c;
}

std::vector<MN> NPSESolver::mode_set() const {
    std::vector<MN> out;
    for (int m = 0; m <= o.M; ++m)
        for (int n = -o.N; n <= o.N; ++n) {
            if (m == 0 && n < 0) continue;
            if (m == 0 && n == 0 && !o.mfd) continue;
            out.push_back({m, n});
        }
    return out;
}

static int pow2ceil(double v) { return (int)std::pow(2.0, std::ceil(std::log2(v))); }

void NPSESolver::grid_sizes(int& nt, int& nz) const {
    nt = std::max(2, pow2ceil(std::max(o.pad * (2 * o.M + 1), 2)));
    nz = o.N == 0 ? 1 : std::max(2, pow2ceil(o.pad * (2 * o.N + 1)));
}

namespace {
struct MState {
    std::vector<cplx> q, qx, NF;
    cplx alpha = 0, alpha_old = 0, theta = 0, theta_old = 0, E = 1;
    bool seeded = false, has_old = false;
    std::vector<double> beta, by, bx;
    std::vector<std::vector<cplx>> hist_q, hist_N;
};

inline int wrap(int a, int n) { return ((a % n) + n) % n; }

// coef[mode] (nv*ny, node-major j*nv+v) -> real field [nv][ny][nt][nz]
void to_physical(const std::vector<MN>& modes, const std::vector<std::vector<cplx>>& coef,
                 int nv, int ny, int nt, int nz, std::vector<double>& f) {
    f.assign((size_t)nv * ny * nt * nz, 0.0);
    const double tp = 2 * PI;
#pragma omp parallel for collapse(2)
    for (int v = 0; v < nv; ++v)
        for (int j = 0; j < ny; ++j) {
            std::vector<cplx> S((size_t)nt * nz, 0.0);
            for (size_t k = 0; k < modes.size(); ++k) {
                int m = modes[k].first, n = modes[k].second;
                cplx c = coef[k][(size_t)j * nv + v];
                S[(size_t)wrap(m, nt) * nz + wrap(n, nz)] += c;
                if (!(m == 0 && n == 0)) S[(size_t)wrap(-m, nt) * nz + wrap(-n, nz)] += std::conj(c);
            }
            for (int kt = 0; kt < nt; ++kt)
                for (int l = 0; l < nz; ++l) {
                    cplx s = 0;
                    for (int a = 0; a < nt; ++a)
                        for (int b = 0; b < nz; ++b) {
                            cplx Sab = S[(size_t)a * nz + b];
                            if (Sab == cplx(0.0)) continue;
                            s += Sab * std::polar(1.0, -tp * a * kt / nt) *
                                 std::polar(1.0, tp * b * l / nz);
                        }
                    f[(((size_t)v * ny + j) * nt + kt) * nz + l] = s.real();
                }
        }
}

// real field [nv][ny][nt][nz] -> modal coefficient (ny, nv) of each mode
void to_modal(const std::vector<MN>& modes, const std::vector<double>& f, int nv, int ny,
              int nt, int nz, std::vector<std::vector<cplx>>& out) {
    out.assign(modes.size(), std::vector<cplx>((size_t)ny * nv));
    const double tp = 2 * PI;
#pragma omp parallel for collapse(2)
    for (int v = 0; v < nv; ++v)
        for (int j = 0; j < ny; ++j)
            for (size_t k = 0; k < modes.size(); ++k) {
                int m = modes[k].first, n = modes[k].second;
                cplx s = 0;
                for (int kt = 0; kt < nt; ++kt)
                    for (int l = 0; l < nz; ++l)
                        s += f[(((size_t)v * ny + j) * nt + kt) * nz + l] *
                             std::polar(1.0, tp * wrap(m, nt) * kt / nt) *
                             std::polar(1.0, -tp * wrap(n, nz) * l / nz);
                out[k][(size_t)j * nv + v] = s / double(nt) / double(nz);
            }
}

cplx cinner(const cplx* a, const cplx* b, const std::vector<double>& w2, const Vec& w,
            int ny, int nv) {
    cplx s = 0;
    for (int j = 0; j < ny; ++j)
        for (int v = 0; v < nv; ++v) s += std::conj(a[j * nv + v]) * b[j * nv + v] * w2[v] * w[j];
    return s;
}
}  // namespace

NPSEResult NPSESolver::march(double f0, double beta0, int n_az0,
                             const std::map<MN, double>& amps_in, int i0, int i1,
                             double c_guess) {
    const BaseFlow& bf = s.bf;
    const Gas& g = bf.gas;
    const Grid& gr = bf.grid;
    const int ny = bf.ny, nv = bf.nv, n = ny * nv;
    if (i1 < 0) i1 = bf.nx - 1;
    std::map<MN, double> amps = amps_in;
    if (amps.empty()) amps[{1, 0}] = 1e-3;
    const double w0 = 2 * PI * f0;
    std::vector<MN> modes = mode_set();
    const int nm = (int)modes.size();
    for (auto& kv : amps)
        if (std::find(modes.begin(), modes.end(), kv.first) == modes.end())
            throw std::runtime_error("seeded mode outside the mode set");
    auto mode_of = [&](int m, int nn) {
        Mode md;
        md.f_hz = m * f0;
        md.beta = nn * beta0;
        md.n_az = n_az0 < 0 ? -1 : nn * n_az0;
        return md;
    };
    int nt, nz;
    grid_sizes(nt, nz);
    // ---------------------------------------------- initial station
    double ue0 = bf.edge.at("u_e")[i0];
    std::vector<MState> st(nm);
    std::vector<Mode> seedm;
    std::vector<int> seedk;
    for (int k = 0; k < nm; ++k) {
        st[k].q.assign(n, 0.0);
        st[k].qx.assign(n, 0.0);
        std::vector<double> bx;
        s.spanwise(i0, mode_of(0, modes[k].second), st[k].beta, st[k].by, bx);
        if (amps.count(modes[k])) {
            st[k].seeded = true;
            seedm.push_back(mode_of(modes[k].first, modes[k].second));
            seedk.push_back(k);
        }
    }
    auto found = s.lst_batch(i0, seedm, c_guess);
    for (size_t t = 0; t < seedk.size(); ++t) {
        int k = seedk[t];
        if (!found[t].found) throw std::runtime_error("no LST mode for a seed");
        std::vector<cplx> v = found[t].v;
        int jm = 0;
        for (int j = 0; j < ny; ++j)
            if (std::abs(v[j * nv + g.i_u]) > std::abs(v[jm * nv + g.i_u])) jm = j;
        cplx U = v[jm * nv + g.i_u];
        for (auto& e : v) e = e / U * amps[modes[k]] * ue0;
        st[k].q = v;
        st[k].alpha = found[t].alpha;
    }
    int k10 = -1;
    for (int k = 0; k < nm; ++k)
        if (modes[k] == MN(1, 0)) k10 = k;
    auto lock = [&](bool with_dx, double dx) {
        for (int k = 0; k < nm; ++k) {
            int m = modes[k].first;
            if (st[k].seeded && m > 0) continue;
            double a = (m == 0 || k10 < 0) ? 0.0 : m * st[k10].alpha.real();
            st[k].alpha = a;
            if (with_dx && st[k].has_old) {
                st[k].theta = st[k].theta_old + 0.5 * (st[k].alpha + st[k].alpha_old) * dx;
                st[k].E = std::exp(cplx(0, 1) * st[k].theta);
            }
        }
    };
    lock(false, 0.0);
    NPSEResult R;
    R.modes = modes;
    R.f0_hz = f0;
    R.beta0 = beta0;
    auto record = [&](int i, const std::vector<double>& q, const std::vector<double>& dpdq) {
        double ue = bf.edge.at("u_e")[i], Te = bf.edge.at("T_e")[i], pe = bf.edge.at("p_e")[i];
        (void)q;
        R.x.push_back(bf.x[i]);
        for (int k = 0; k < nm; ++k) {
            double um = 0, tm = 0;
            for (int j = 0; j < ny; ++j) {
                um = std::max(um, std::abs(st[k].q[j * nv + g.i_u] * st[k].E));
                tm = std::max(tm, std::abs(st[k].q[j * nv + g.i_T] * st[k].E));
            }
            cplx pw = 0;
            for (int v = 0; v < nv; ++v) pw += dpdq[v] * (st[k].q[v] * st[k].E);
            R.alpha[modes[k]].push_back(st[k].alpha);
            R.u_max[modes[k]].push_back(um / ue);
            R.T_max[modes[k]].push_back(tm / Te);
            R.p_wall[modes[k]].push_back(std::abs(pw) / pe);
            R.N[modes[k]].push_back(-st[k].theta.imag());
        }
    };
    {
        StationData sd0 = s.prepare(i0, false);
        record(i0, sd0.q, sd0.dpdq);
    }
    for (int k = 0; k < nm; ++k) st[k].hist_q.push_back(st[k].q);
    std::vector<double> xs = {bf.x[i0]};
    // base fields of a station in [nv][ny]
    std::vector<MetricPt> met;
    Vec rr;
    for (int i = i0 + 1; i <= i1; ++i) {
        const double dx = bf.x[i] - bf.x[i - 1];
        StationData sd = s.prepare(i, s.opt.nonparallel);
        s.upload(sd, s.opt.nonparallel);
        bf.geo.metric(i, gr.y, met, rr);
        const std::vector<double>& q0 = sd.q;
        const double* qx0 = &bf.qx[(size_t)i * nv * ny];
        const double* qy0 = &bf.qy[(size_t)i * nv * ny];
        const double* qz0 = &bf.qz[(size_t)i * nv * ny];
        int order = std::min(s.opt.order, (int)xs.size());
        std::vector<double> xsb(xs.end() - order, xs.end());
        xsb.push_back(bf.x[i]);
        std::vector<double> cb = bdf(xsb, order);
        for (int k = 0; k < nm; ++k) {
            MState& m = st[k];
            m.theta_old = m.theta;
            m.alpha_old = m.alpha;
            m.has_old = true;
            m.theta = m.theta + m.alpha * dx;
            m.E = std::exp(cplx(0, 1) * m.theta);
            s.spanwise(i, mode_of(0, modes[k].second), m.beta, m.by, m.bx);
        }
        // reference fluxes of the base flow
        const int NF = 5;
        std::vector<double> refF((size_t)NF * nv * ny);
        for (int j = 0; j < ny; ++j) {
            cd a[NVM], b[NVM], c[NVM], d[NVM], o[5][NVM];
            for (int v = 0; v < nv; ++v) {
                a[v] = C(q0[(size_t)v * ny + j]); b[v] = C(qx0[(size_t)v * ny + j]);
                c[v] = C(qy0[(size_t)v * ny + j]); d[v] = C(qz0[(size_t)v * ny + j]);
            }
            fluxes(g, s.md, a, b, c, d, met[j], j, nullptr, true, o[0], o[1], o[2], o[3]);
            conservative(g, a, o[4]);
            for (int t = 0; t < NF; ++t)
                for (int v = 0; v < nv; ++v) refF[((size_t)t * nv + v) * ny + j] = o[t][v].r;
        }
        std::vector<std::vector<cplx>> NLT;
        int it = 0;
        double res_nl = INFINITY;
        const double* Jst = sd.J.data();
        auto JA = [&](int key, int j, int a, int c) {
            return Jst[(((size_t)key * ny + j) * nv + a) * nv + c];
        };
        for (it = 0; it < o.nl_iter; ++it) {
            poke();
            // ---------------- nonlinear flux residuals
            std::vector<std::vector<cplx>> cq(nm), cx(nm), cy(nm), cz(nm);
            for (int k = 0; k < nm; ++k) {
                const MState& m = st[k];
                cq[k].resize(n); cx[k].resize(n); cy[k].resize(n); cz[k].resize(n);
                for (int j = 0; j < ny; ++j)
                    for (int v = 0; v < nv; ++v) {
                        cplx qh = m.q[j * nv + v];
                        cplx dy = 0;
                        for (int t = 0; t < ny; ++t) {
                            double dd = gr.d1(j, t);
                            if (dd != 0.0) dy += dd * m.q[t * nv + v];
                        }
                        cq[k][j * nv + v] = qh * m.E;
                        cx[k][j * nv + v] = (cplx(0, 1) * m.alpha * qh + m.qx[j * nv + v]) * m.E;
                        cy[k][j * nv + v] = dy * m.E;
                        cz[k][j * nv + v] = cplx(0, m.beta[j]) * qh * m.E;
                    }
            }
            std::vector<double> qp, qxp, qyp, qzp;
            to_physical(modes, cq, nv, ny, nt, nz, qp);
            to_physical(modes, cx, nv, ny, nt, nz, qxp);
            to_physical(modes, cy, nv, ny, nt, nz, qyp);
            to_physical(modes, cz, nv, ny, nt, nz, qzp);
            const size_t P = (size_t)nt * nz;
            double Tmin = INFINITY;
            for (int j = 0; j < ny; ++j)
                for (size_t p = 0; p < P; ++p) {
                    Tmin = std::min(Tmin, q0[(size_t)g.i_T * ny + j] + qp[((size_t)g.i_T * ny + j) * P + p]);
                    Tmin = std::min(Tmin, q0[(size_t)g.i_Tv * ny + j] + qp[((size_t)g.i_Tv * ny + j) * P + p]);
                }
            if (!std::isfinite(Tmin) || Tmin <= 0.0) {
                char buf[300];
                snprintf(buf, sizeof buf, "NPSE disturbance drives T or Tve negative at x=%g: "
                         "the amplitude is beyond what the harmonic truncation can carry "
                         "(raise n_harmonics/pad or lower the seed amplitude)", bf.x[i]);
                throw std::runtime_error(buf);
            }
            std::vector<std::vector<double>> dF(NF, std::vector<double>((size_t)nv * ny * P));
#pragma omp parallel for collapse(2)
            for (int j = 0; j < ny; ++j)
                for (long long p = 0; p < (long long)P; ++p) {
                    cd a[NVM], b[NVM], c[NVM], d[NVM], ob[5][NVM];
                    for (int v = 0; v < nv; ++v) {
                        size_t ix = ((size_t)v * ny + j) * P + p;
                        a[v] = C(q0[(size_t)v * ny + j] + qp[ix]);
                        b[v] = C(qx0[(size_t)v * ny + j] + qxp[ix]);
                        c[v] = C(qy0[(size_t)v * ny + j] + qyp[ix]);
                        d[v] = C(qz0[(size_t)v * ny + j] + qzp[ix]);
                    }
                    fluxes(g, s.md, a, b, c, d, met[j], j, nullptr, true, ob[0], ob[1], ob[2], ob[3]);
                    conservative(g, a, ob[4]);
                    for (int t = 0; t < NF; ++t)
                        for (int v = 0; v < nv; ++v)
                            dF[t][((size_t)v * ny + j) * P + p] =
                                ob[t][v].r - refF[((size_t)t * nv + v) * ny + j];
                }
            std::vector<std::vector<std::vector<cplx>>> spec(NF);
            for (int t = 0; t < NF; ++t) to_modal(modes, dF[t], nv, ny, nt, nz, spec[t]);
            // N_X = spec / E - linearised; families F(A), G(B), H(C), E(Eq), U(Gam)
            std::vector<std::vector<cplx>> NLTn(nm, std::vector<cplx>(n));
            for (int k = 0; k < nm; ++k) {
                MState& m = st[k];
                const int mm = modes[k].first;
                std::vector<cplx> qy(n, 0.0), gx(n), gz(n);
                for (int j = 0; j < ny; ++j)
                    for (int v = 0; v < nv; ++v) {
                        for (int t = 0; t < ny; ++t) {
                            double dd = gr.d1(j, t);
                            if (dd != 0.0) qy[j * nv + v] += dd * m.q[t * nv + v];
                        }
                        gx[j * nv + v] = cplx(0, 1) * m.alpha * m.q[j * nv + v] + m.qx[j * nv + v];
                        gz[j * nv + v] = cplx(0, m.beta[j]) * m.q[j * nv + v];
                    }
                std::vector<cplx> Nf[5];
                const int base[4] = {K_A, K_B, K_C, K_EQ};
                for (int t = 0; t < 5; ++t) {
                    Nf[t].assign(n, 0.0);
                    for (int j = 0; j < ny; ++j)
                        for (int a = 0; a < nv; ++a) {
                            cplx lin = 0;
                            for (int c = 0; c < nv; ++c) {
                                const cplx qc = m.q[j * nv + c];
                                if (t < 4) {
                                    int k0 = base[t];
                                    int kx = t < 3 ? k0 + 1 : K_EX;
                                    lin += JA(k0, j, a, c) * qc + JA(kx, j, a, c) * gx[j * nv + c] +
                                           JA(kx + 1, j, a, c) * qy[j * nv + c] +
                                           JA(kx + 2, j, a, c) * gz[j * nv + c];
                                } else lin += JA(K_GAM, j, a, c) * qc;
                            }
                            Nf[t][j * nv + a] = spec[t][k][j * nv + a] / m.E - lin;
                        }
                }
                // Nf: 0 F, 1 G, 2 H, 3 E, 4 U
                std::vector<cplx> dNF(n, 0.0);
                int oN = std::min(order, (int)m.hist_N.size());
                if (oN > 0) {
                    std::vector<double> xn(xs.end() - oN, xs.end());
                    xn.push_back(bf.x[i]);
                    std::vector<double> cN = bdf(xn, oN);
                    for (int e = 0; e < n; ++e) {
                        cplx pst = 0;
                        for (int t = 0; t < oN; ++t)
                            pst += cN[t] * m.hist_N[m.hist_N.size() - oN + t][e];
                        dNF[e] = cN.back() * Nf[0][e] + pst;
                    }
                }
                for (int j = 0; j < ny; ++j)
                    for (int a = 0; a < nv; ++a) {
                        cplx dG = 0;
                        for (int t = 0; t < ny; ++t) {
                            double dd = gr.d1(j, t);
                            if (dd != 0.0) dG += dd * Nf[1][t * nv + a];
                        }
                        int e = j * nv + a;
                        NLTn[k][e] = cplx(0, -mm * w0) * Nf[4][e] + cplx(0, 1) * m.alpha * Nf[0][e] +
                                     dNF[e] + dG + cplx(0, m.beta[j]) * Nf[2][e] + Nf[3][e];
                    }
                m.NF = Nf[0];
            }
            if (NLT.empty() || o.relax >= 1.0) NLT = NLTn;
            else
                for (int k = 0; k < nm; ++k)
                    for (int e = 0; e < n; ++e)
                        NLT[k][e] = (1 - o.relax) * NLT[k][e] + o.relax * NLTn[k][e];
            // ---------------- forced linear solves (one batch)
            std::vector<double> om(nm), b((size_t)nm * ny), by((size_t)nm * ny), bx((size_t)nm * ny), sst(nm, 0.0);
            std::vector<cplx> al(nm), dadx(nm), past((size_t)nm * n, 0.0), frc((size_t)nm * n), qo((size_t)nm * n);
            std::vector<int> m0(nm), neu(nm), fl(nm);
            for (int k = 0; k < nm; ++k) {
                MState& m = st[k];
                om[k] = modes[k].first * w0;
                std::copy(m.beta.begin(), m.beta.end(), b.begin() + (size_t)k * ny);
                std::copy(m.by.begin(), m.by.end(), by.begin() + (size_t)k * ny);
                std::copy(m.bx.begin(), m.bx.end(), bx.begin() + (size_t)k * ny);
                al[k] = m.alpha;
                dadx[k] = (m.alpha - m.alpha_old) / dx;
                if (s.opt.stabilize > 0.0 && std::abs(m.alpha.real()) > 0)
                    sst[k] = s.opt.stabilize * std::max(0.5 / std::abs(m.alpha.real()) - dx, 0.0);
                for (int t = 0; t < order; ++t) {
                    const auto& h = m.hist_q[m.hist_q.size() - order + t];
                    for (int e = 0; e < n; ++e) past[(size_t)k * n + e] += cb[t] * h[e];
                }
                std::copy(NLT[k].begin(), NLT[k].end(), frc.begin() + (size_t)k * n);
                m0[k] = modes[k].first == 0;
                neu[k] = modes[k] == MN(0, 0);
            }
            for (int c0 = 0; c0 < nm; c0 += s.bmax) {
                int B = std::min(s.bmax, nm - c0);
                int r = pse_solve(s.h, B, &om[c0], &b[(size_t)c0 * ny], &by[(size_t)c0 * ny],
                                  &bx[(size_t)c0 * ny], &sst[c0], (double*)&al[c0],
                                  (double*)&dadx[c0], &m0[c0], &neu[c0],
                                  (double*)&past[(size_t)c0 * n], (double*)&frc[(size_t)c0 * n],
                                  cb.back(), (double*)&qo[(size_t)c0 * n], &fl[c0]);
                if (r != 0) throw std::runtime_error("pse_solve failed");
            }
            double change = 0.0;
            for (int k = 0; k < nm; ++k) {
                MState& m = st[k];
                double d2 = 0;
                for (int e = 0; e < n; ++e) {
                    cplx qn = qo[(size_t)k * n + e];
                    d2 += std::norm(qn - m.q[e]);
                    m.q[e] = qn;
                    m.qx[e] = cb.back() * qn + past[(size_t)k * n + e];
                }
                change = std::max(change, std::sqrt(d2));
                if (m.seeded && modes[k].first > 0) {
                    cplx da = cplx(0, -1) * cinner(m.q.data(), m.qx.data(), sd.w2, gr.w, ny, nv) /
                              cinner(m.q.data(), m.q.data(), sd.w2, gr.w, ny, nv);
                    m.alpha += da;
                    m.theta = m.theta_old + 0.5 * (m.alpha + m.alpha_old) * dx;
                    m.E = std::exp(cplx(0, 1) * m.theta);
                }
            }
            lock(true, dx);
            double scale = 0;
            for (int k = 0; k < nm; ++k)
                if (st[k].seeded) {
                    double s2 = 0;
                    for (auto& e : st[k].q) s2 += std::norm(e);
                    scale = std::max(scale, std::sqrt(s2));
                }
            res_nl = change / std::max(scale, 1e-300);
            if (res_nl < o.nl_tol) break;
        }
        for (int k = 0; k < nm; ++k) {
            MState& m = st[k];
            m.hist_q.push_back(m.q);
            m.hist_N.push_back(m.NF.empty() ? std::vector<cplx>(n, 0.0) : m.NF);
            if (m.hist_q.size() > 3) m.hist_q.erase(m.hist_q.begin());
            if (m.hist_N.size() > 3) m.hist_N.erase(m.hist_N.begin());
        }
        xs.push_back(bf.x[i]);
        if (xs.size() > 3) xs.erase(xs.begin());
        R.iters.push_back(std::min(it + 1, o.nl_iter));
        R.nl_res.push_back(res_nl);
        record(i, sd.q, sd.dpdq);
    }
    return R;
}

}  // namespace pse
