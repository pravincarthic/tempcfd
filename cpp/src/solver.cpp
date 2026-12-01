// Host driver of the batched LST / LPSE kernels.
#include "pse/solver.hpp"
#include "pse/kernels_api.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>

namespace pse {

static const int OFF = 4, M_NODES = 4;

static std::vector<double> offsets(const Grid& g, const Vec& D) {
    std::vector<double> o((size_t)g.ny * 9, 0.0);
    for (int j = 0; j < g.ny; ++j)
        for (int k = std::max(0, j - OFF); k <= std::min(g.ny - 1, j + OFF); ++k)
            o[(size_t)j * 9 + (k - j + OFF)] = D[(size_t)j * g.ny + k];
    for (int j = 0; j < g.ny; ++j)
        for (int k = 0; k < g.ny; ++k)
            if (std::abs(k - j) > OFF && D[(size_t)j * g.ny + k] != 0.0)
                throw std::runtime_error("operator bandwidth exceeds 4 nodes");
    return o;
}

static std::vector<double> bdf_coefficients(const std::vector<double>& xs, int order) {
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

Solver::Solver(const BaseFlow& b, const Model& m, const WallBC& w, const PSEOptions& o,
               int batch, int local_rank, int kry)
    : bf(b), md(m), bc(w), opt(o), bmax(batch), krylov(kry) {
    if (bc.vibrational == "equilibrium") bc.vibrational = "isothermal";
    if (pse_backend() == 1 && pse_set_device(local_rank) < 0)
        throw std::runtime_error("CUDA build but no CUDA device");
    d1off = offsets(bf.grid, bf.grid.D1);
    d2off = offsets(bf.grid, bf.grid.D2);
    h = pse_create(bmax, bf.ny, bf.nv, M_NODES, krylov);
    if (!h) throw std::runtime_error("pse_create failed");
}

Solver::~Solver() {
    if (h) pse_destroy(h);
}

void (*progress_hook)() = nullptr;

size_t Solver::store_size() const { return (size_t)bf.nx * NKEYS * bf.ny * bf.nv * bf.nv; }

void Solver::build_store() {
    Jown.assign(store_size(), 0.0);
    compute_jacobian_store(bf, md, opt.species_floor, Jown.data());
    Jstore = Jown.data();
}

void Solver::station_q(int i, std::vector<double>& q) const {
    const int ny = bf.ny, nv = bf.nv, ns = bf.gas.ns;
    q.assign(bf.Q(i), bf.Q(i) + (size_t)nv * ny);
    for (int j = 0; j < ny; ++j) {
        double rho = 0;
        for (int s = 0; s < ns; ++s) rho += q[(size_t)s * ny + j];
        for (int s = 0; s < ns; ++s)
            q[(size_t)s * ny + j] = std::max(q[(size_t)s * ny + j], opt.species_floor * rho);
    }
}

StationData Solver::prepare(int i, bool nonparallel) const {
    const Gas& g = bf.gas;
    const Grid& gr = bf.grid;
    const int ny = bf.ny, nv = bf.nv, ns = g.ns;
    const size_t JS = (size_t)NKEYS * ny * nv * nv, NN = (size_t)nv * nv;
    StationData sd;
    station_q(i, sd.q);
    const std::vector<double>& q = sd.q;
    auto Q = [&](int v, int j) { return q[(size_t)v * ny + j]; };
    sd.ue = bf.edge.at("u_e")[i];
    sd.Te = bf.edge.at("T_e")[i];
    // Jacobians and their y / x derivatives
    const double* J = &Jstore[(size_t)i * JS];
    sd.J.assign(J, J + JS);
    sd.Jy.assign(JS, 0.0);
    for (int key = 0; key < NKEYS; ++key)
        for (int j = 0; j < ny; ++j) {
            double* o = &sd.Jy[((size_t)key * ny + j) * NN];
            for (int k = 0; k < ny; ++k) {
                double d = gr.d1(j, k);
                if (d == 0.0) continue;
                const double* s = &J[((size_t)key * ny + k) * NN];
                for (size_t e = 0; e < NN; ++e) o[e] += d * s[e];
            }
        }
    sd.Jx.assign(JS, 0.0);
    if (nonparallel && bf.nx > 1) {
        int im = std::max(i - 1, 0), ip = std::min(i + 1, bf.nx - 1);
        double dx = bf.x[ip] - bf.x[im];
        const double* Jm = &Jstore[(size_t)im * JS];
        const double* Jp = &Jstore[(size_t)ip * JS];
        for (size_t e = 0; e < JS; ++e) sd.Jx[e] = (Jp[e] - Jm[e]) / dx;
    }
    // ------------------------------------------------- boundary operator
    std::vector<double> rho(ny, 0.0);
    for (int j = 0; j < ny; ++j)
        for (int s = 0; s < ns; ++s) rho[j] += Q(s, j);
    sd.rho = rho;
    std::vector<int> trace;
    if (opt.trace_threshold > 0.0)
        for (int s = 0; s < ns; ++s) {
            double ym = -1;
            for (int j = 0; j < ny; ++j) ym = std::max(ym, Q(s, j) / rho[j]);
            if (ym < opt.trace_threshold) trace.push_back(s);
        }
    auto is_trace = [&](int s) { return std::find(trace.begin(), trace.end(), s) != trace.end(); };
    for (int k = 0; k < nv; ++k)
        if (!is_trace(k)) sd.active.push_back(k);
    const int na = (int)sd.active.size();
    sd.col.resize(nv);
    {
        double rho_e = 0;
        for (int s = 0; s < ns; ++s) rho_e += std::abs(Q(s, ny - 1));
        for (int k = 0; k < nv; ++k)
            sd.col[k] = std::max(std::abs(Q(k, ny - 1)), k < ns ? 1e-20 * rho_e : 1e-30);
        double cu = std::max(std::abs(Q(g.i_u, ny - 1)), 1.0);
        for (int k = g.i_u; k <= g.i_w; ++k) sd.col[k] = cu;
    }
    sd.Tmap.assign((size_t)nv * na, 0.0);
    for (int a = 0; a < na; ++a) sd.Tmap[(size_t)sd.active[a] * na + a] = 1.0;
    for (int s : trace)
        for (int a = 0; a < na; ++a)
            if (sd.active[a] < ns)
                sd.Tmap[(size_t)s * na + a] = Q(s, ny - 1) / rho[ny - 1];
    int keep = -1;
    for (int s = 0; s < ns; ++s)
        if (!is_trace(s) && (keep < 0 || Q(s, 0) > Q(keep, 0))) keep = s;
    sd.keep = keep;
    // wall + trace rows in node-offset form Bw[j][o][a][c]
    sd.Bw.assign((size_t)ny * 9 * NN, 0.0);
    auto B = [&](int j, int k, int a, int c) -> double& {
        return sd.Bw[(((size_t)j * 9 + (k - j + OFF)) * nv + a) * nv + c];
    };
    std::vector<char> excl((size_t)ny * nv, 0);
    for (int s = 0; s < ns; ++s) {
        if (s == keep || is_trace(s)) continue;
        std::map<int, double> cols;            // global column -> value
        if (bc.catalytic == "supercatalytic") {
            cols[s] = 1.0;
            for (int r = 0; r < ns; ++r) cols[r] -= Q(s, 0) / rho[0];
        } else {
            const double* B0 = &J[(((size_t)K_B * ny + 0) * nv + s) * nv];
            const double* By0 = &J[(((size_t)K_BY * ny + 0) * nv + s) * nv];
            for (int c = 0; c < nv; ++c)
                if (c != g.i_v && B0[c] != 0.0) cols[c] += B0[c];
            for (int k = 0; k < ny; ++k) {
                double d = gr.d1(0, k);
                if (d == 0.0) continue;
                for (int c = 0; c < nv; ++c)
                    if (By0[c] != 0.0) cols[k * nv + c] += By0[c] * d;
            }
            double sc = 0;
            for (auto& kv : cols) sc = std::max(sc, std::abs(kv.second));
            if (cols.empty()) sc = 1.0;
            for (auto& kv : cols) kv.second /= sc;
        }
        for (auto& kv : cols) B(0, kv.first / nv, s, kv.first % nv) += kv.second;
        excl[s] = 1;
    }
    for (int iv : {g.i_u, g.i_v, g.i_w}) { B(0, 0, iv, iv) += 1.0; excl[iv] = 1; }
    for (int t = 0; t < 2; ++t) {
        int iv = t == 0 ? g.i_T : g.i_Tv;
        const std::string& kind = t == 0 ? bc.thermal : bc.vibrational;
        if (kind == "adiabatic") {
            for (int k = 0; k < ny; ++k)
                if (gr.d1(0, k) != 0.0) B(0, k, iv, iv) += gr.d1(0, k);
        } else B(0, 0, iv, iv) += 1.0;
        excl[iv] = 1;
    }
    for (int j = 0; j < ny; ++j)
        for (int s : trace) {
            double Ys = Q(s, j) / rho[j];
            B(j, j, s, s) += 1.0;
            for (int k = 0; k < ns; ++k) B(j, j, s, k) -= Ys;
            excl[(size_t)j * nv + s] = 1;
        }
    for (int k : sd.active) excl[(size_t)(ny - 1) * nv + k] = 1;
    excl[keep] = 1;
    if (opt.far != "asymptotic") {
        for (int k : sd.active) {
            int j = ny - 1;
            if (opt.far == "neumann") {
                for (int c = 0; c < ny; ++c)
                    if (gr.d1(j, c) != 0.0) B(j, c, k, k) += gr.d1(j, c);
            } else B(j, j, k, k) += 1.0;
        }
    }
    sd.Pn.assign((size_t)ny * NN, 0.0);
    for (int j = 0; j < ny; ++j)
        for (int a = 0; a < nv; ++a)
            if (!excl[(size_t)j * nv + a]) sd.Pn[((size_t)j * nv + a) * nv + a] = 1.0;
    for (int s = 0; s < ns; ++s) sd.Pn[(size_t)keep * nv + s] = 1.0;
    // ------------------------------------------------- scaling, diagnostics
    double rmax = *std::max_element(rho.begin(), rho.end());
    sd.qref.resize(nv);
    for (int k = 0; k < nv; ++k)
        sd.qref[k] = k < ns ? rmax : (k <= g.i_w ? sd.ue : sd.Te);
    sd.w2.resize(nv);
    for (int k = 0; k < nv; ++k) sd.w2[k] = 1.0 / (sd.qref[k] * sd.qref[k]);
    sd.dpdq.resize((size_t)ny * nv);
    for (int j = 0; j < ny; ++j) {
        cd qc[NVM];
        for (int k = 0; k < nv; ++k) qc[k] = C(Q(k, j));
        for (int k = 0; k < nv; ++k) {
            cd p[NVM];
            for (int c = 0; c < nv; ++c) p[c] = qc[c];
            p[k].i = CS_H;
            sd.dpdq[(size_t)j * nv + k] = pressure(g, p, p[g.i_T], p[g.i_Tv]).i / CS_H;
        }
    }
    double d99 = bf.edge.at("delta99")[i];
    sd.kc = (int)(std::lower_bound(gr.y.begin(), gr.y.end(), 4.0 * d99) - gr.y.begin());
    sd.ke = (int)(std::lower_bound(gr.y.begin(), gr.y.end(), 2.0 * d99) - gr.y.begin());
    return sd;
}

void Solver::upload(const StationData& sd, bool nonparallel) {
    const Gas& g = bf.gas;
    pse_set_station(h, sd.J.data(), sd.Jy.data(), sd.Jx.data(), d1off.data(), d2off.data(),
                    sd.Pn.data(), sd.Bw.data(), sd.qref.data(), bf.grid.w.data(),
                    sd.w2.data(), (int)sd.active.size(), sd.active.data(), sd.Tmap.data(),
                    sd.col.data(), opt.far == "asymptotic" ? 1 : 0, sd.dpdq.data(),
                    sd.rho.data(), sd.kc, sd.ke, g.i_u, g.i_v, g.i_w, nonparallel ? 1 : 0,
                    opt.mixed ? 1 : 0);
}

void Solver::spanwise(int i, const Mode& m, std::vector<double>& b, std::vector<double>& by,
                      std::vector<double>& bx) const {
    const int ny = bf.ny;
    b.assign(ny, m.beta);
    by.assign(ny, 0.0);
    bx.assign(ny, 0.0);
    if (m.n_az >= 0 && bf.geo.axisymmetric) {
        std::vector<MetricPt> mt;
        Vec r;
        bf.geo.metric(i, bf.grid.y, mt, r);
        for (int j = 0; j < ny; ++j) b[j] = m.n_az / r[j];
        for (int j = 0; j < ny; ++j) {
            double s = 0;
            for (int k = 0; k < ny; ++k) s += bf.grid.d1(j, k) * b[k];
            by[j] = s;
            bx[j] = -b[j] * mt[j].a_s / mt[j].l;
        }
    }
}

double Solver::inner(const cplx* a, const cplx* b, const std::vector<double>& w2) const {
    const int ny = bf.ny, nv = bf.nv;
    cplx s = 0;
    for (int j = 0; j < ny; ++j)
        for (int v = 0; v < nv; ++v)
            s += std::conj(a[j * nv + v]) * b[j * nv + v] * w2[v] * bf.grid.w[j];
    return std::abs(s);
}

double Solver::energy(const cplx* v, const std::vector<double>& q) const {
    const Gas& g = bf.gas;
    const int ny = bf.ny, nv = bf.nv;
    if (opt.energy_norm == "umax") {
        double m = 0;
        for (int j = 0; j < ny; ++j) m = std::max(m, std::abs(v[j * nv + g.i_u]));
        return m;
    }
    double s = 0;
    for (int j = 0; j < ny; ++j) {
        double rho = 0;
        for (int k = 0; k < g.ns; ++k) rho += q[(size_t)k * ny + j];
        s += rho * (std::norm(v[j * nv + g.i_u]) + std::norm(v[j * nv + g.i_v]) +
                    std::norm(v[j * nv + g.i_w])) * bf.grid.w[j];
    }
    return std::sqrt(std::abs(s));
}

// ------------------------------------------------------------- LST start
std::vector<Solver::Start> Solver::lst_batch(int i0, const std::vector<Mode>& modes,
                                             double c_guess) {
    const int ny = bf.ny, n = ny * bf.nv;
    std::vector<Start> out;
    StationData sd = prepare(i0, false);
    upload(sd, false);
    for (size_t c0 = 0; c0 < modes.size(); c0 += bmax) {
        int B = (int)std::min<size_t>(bmax, modes.size() - c0);
        std::vector<double> om(B), b((size_t)B * ny), by((size_t)B * ny), bx;
        std::vector<cplx> sig(B), a(B), V((size_t)B * n);
        std::vector<double> dg((size_t)B * 8);
        for (int k = 0; k < B; ++k) {
            std::vector<double> bb, yy;
            spanwise(i0, modes[c0 + k], bb, yy, bx);
            std::copy(bb.begin(), bb.end(), b.begin() + (size_t)k * ny);
            std::copy(yy.begin(), yy.end(), by.begin() + (size_t)k * ny);
            om[k] = 2 * PI * modes[c0 + k].f_hz;
            sig[k] = om[k] / (c_guess * sd.ue) * cplx(1.0, -0.02);
        }
        int r = pse_lst(h, B, om.data(), b.data(), by.data(), (double*)sig.data(), 25, krylov,
                        0.6, 1.1, 1e-3, 0.3, sd.ue, 1e-9, 30, 1e-6, (double*)a.data(),
                        (double*)V.data(), dg.data());
        if (r != 0) throw std::runtime_error("pse_lst failed");
        for (int k = 0; k < B; ++k) {
            Start s;
            if (dg[k * 8] >= 0.5) {
                s.found = true;
                s.alpha = a[k];
                s.v.assign(V.begin() + (size_t)k * n, V.begin() + (size_t)(k + 1) * n);
                s.converged = dg[k * 8 + 1] > 0.5;
                s.far_fraction = dg[k * 8 + 3];
                s.p_wall = dg[k * 8 + 4];
            }
            out.push_back(std::move(s));
        }
    }
    return out;
}

// ------------------------------------------------------------- LPSE march
std::vector<PSEResult> Solver::march(const std::vector<Mode>& modes, int i0, int i1,
                                     double c_guess, bool mode_check) {
    if (i1 < 0) i1 = bf.nx - 1;
    if ((int)modes.size() > bmax) {
        std::vector<PSEResult> out;
        for (size_t c0 = 0; c0 < modes.size(); c0 += bmax) {
            std::vector<Mode> sub(modes.begin() + c0,
                                  modes.begin() + std::min(modes.size(), c0 + bmax));
            auto r = march(sub, i0, i1, c_guess, mode_check);
            out.insert(out.end(), r.begin(), r.end());
        }
        return out;
    }
    const int ny = bf.ny, n = ny * bf.nv, M = (int)modes.size();
    std::vector<Start> found = lst_batch(i0, modes, c_guess);
    std::vector<PSEResult> res(M);
    struct St { cplx alpha; std::vector<std::vector<cplx>> hq; std::vector<cplx> ha; double N = 0, Na = 0; };
    std::vector<St> st(M);
    std::vector<double> q0;
    station_q(i0, q0);
    double ue0 = bf.edge.at("u_e")[i0], Te0 = bf.edge.at("T_e")[i0];
    std::vector<double> w2(bf.nv);
    {
        double rmax = 0;
        for (int j = 0; j < ny; ++j) {
            double r = 0;
            for (int s = 0; s < bf.gas.ns; ++s) r += q0[(size_t)s * ny + j];
            rmax = std::max(rmax, r);
        }
        for (int k = 0; k < bf.nv; ++k) {
            double qr = k < bf.gas.ns ? rmax : (k <= bf.gas.i_w ? ue0 : Te0);
            w2[k] = 1.0 / (qr * qr);
        }
    }
    std::vector<int> alive;
    for (int k = 0; k < M; ++k) {
        PSEResult& r = res[k];
        r.mode = modes[k];
        if (!found[k].found) {
            r.ok = false;
            r.message = "no discrete mode found at the initial station";
            continue;
        }
        cplx a = found[k].alpha;
        std::vector<cplx> v = found[k].v;
        double nr = std::sqrt(inner(v.data(), v.data(), w2));
        for (auto& e : v) e /= nr;
        double om = 2 * PI * modes[k].f_hz;
        r.x.push_back(bf.x[i0]); r.alpha.push_back(a); r.sigma.push_back(-a.imag());
        r.N.push_back(0.0); r.N_alpha.push_back(0.0); r.amplitude.push_back(energy(v.data(), q0));
        r.c_phase.push_back(om / a.real() / ue0);
        r.far_fraction.push_back(found[k].far_fraction); r.p_wall.push_back(found[k].p_wall);
        if (opt.store_modes) r.modes.push_back(v);
        st[k].alpha = a; st[k].hq = {v}; st[k].ha = {a};
        alive.push_back(k);
    }
    std::vector<double> hist_x = {bf.x[i0]};
    std::vector<double> q;
    for (int i = i0 + 1; i <= i1 && !alive.empty(); ++i) {
        poke();
        const int B = (int)alive.size();
        double dx = bf.x[i] - bf.x[i - 1];
        StationData sd = prepare(i, opt.nonparallel);
        upload(sd, opt.nonparallel);
        q = sd.q;
        std::vector<double> om(B), b((size_t)B * ny), by((size_t)B * ny), bx((size_t)B * ny), sst(B, 0.0);
        std::vector<cplx> a0(B), ha(B), past((size_t)B * n, 0.0), qs((size_t)B * n);
        int order = std::min(opt.order, (int)st[alive[0]].hq.size());
        std::vector<double> xs(hist_x.end() - order, hist_x.end());
        xs.push_back(bf.x[i]);
        std::vector<double> cb = bdf_coefficients(xs, order);
        for (int nn = 0; nn < B; ++nn) {
            int k = alive[nn];
            std::vector<double> bb, yy, xx;
            spanwise(i, modes[k], bb, yy, xx);
            std::copy(bb.begin(), bb.end(), b.begin() + (size_t)nn * ny);
            std::copy(yy.begin(), yy.end(), by.begin() + (size_t)nn * ny);
            std::copy(xx.begin(), xx.end(), bx.begin() + (size_t)nn * ny);
            om[nn] = 2 * PI * modes[k].f_hz;
            a0[nn] = st[k].alpha;
            ha[nn] = st[k].ha.back();
            auto& hq = st[k].hq;
            for (int m = 0; m < order; ++m) {
                const auto& h = hq[hq.size() - order + m];
                for (int e = 0; e < n; ++e) past[(size_t)nn * n + e] += cb[m] * h[e];
            }
            std::copy(hq.back().begin(), hq.back().end(), qs.begin() + (size_t)nn * n);
            if (opt.stabilize > 0.0)
                sst[nn] = opt.stabilize *
                          std::max(0.5 / std::max(std::abs(a0[nn].real()), 1e-12) - dx, 0.0);
        }
        std::vector<cplx> a(B), qo((size_t)B * n);
        std::vector<double> dg((size_t)B * 4);
        std::vector<int> its(B), fl(B);
        int r = pse_march(h, B, om.data(), b.data(), by.data(), bx.data(), sst.data(),
                          (double*)a0.data(), (double*)ha.data(), (double*)past.data(),
                          (double*)qs.data(), cb.back(), dx, opt.alpha_tol, opt.alpha_iter,
                          (double*)a.data(), (double*)qo.data(), dg.data(), its.data(), fl.data());
        if (r != 0) throw std::runtime_error("pse_march failed");
        for (int nn = 0; nn < B; ++nn) {
            int k = alive[nn];
            St& s = st[k];
            PSEResult& rr = res[k];
            cplx ak = a[nn];
            std::vector<cplx> qk(qo.begin() + (size_t)nn * n, qo.begin() + (size_t)(nn + 1) * n);
            if (opt.stabilize <= 0.0 &&
                dx < opt.min_step_factor / std::max(std::abs(s.alpha.real()), 1e-12)) {
                char buf[200];
                snprintf(buf, sizeof buf, "dx=%g < 1/|alpha_r| at x=%g: residual ellipticity "
                         "not suppressed (set pse.stabilize)", dx, bf.x[i]);
                rr.message = buf;
            }
            double amp = opt.energy_norm != "umax" ? dg[nn * 4] : energy(qk.data(), q);
            double sigma = -ak.imag() + std::log(std::max(amp, 1e-300) /
                                                 std::max(rr.amplitude.back(), 1e-300)) / dx;
            s.N += sigma * dx;
            s.Na += -0.5 * (ak.imag() + s.alpha.imag()) * dx;
            s.alpha = ak;
            s.hq.push_back(qk);
            s.ha.push_back(ak);
            if (s.hq.size() > 3) { s.hq.erase(s.hq.begin()); s.ha.erase(s.ha.begin()); }
            rr.x.push_back(bf.x[i]); rr.alpha.push_back(ak); rr.sigma.push_back(sigma);
            rr.N.push_back(s.N); rr.N_alpha.push_back(s.Na); rr.amplitude.push_back(amp);
            rr.c_phase.push_back(om[nn] / ak.real() / sd.ue);
            rr.far_fraction.push_back(dg[nn * 4 + 1]); rr.p_wall.push_back(dg[nn * 4 + 2]);
            if (opt.store_modes) rr.modes.push_back(qk);
            if (mode_check && (dg[nn * 4 + 1] > 1e-2 || dg[nn * 4 + 2] < 0.2)) {
                rr.ok = false;
                char buf[200];
                snprintf(buf, sizeof buf, "mode lost at x=%g (far_fraction=%.2e, p_wall=%.2f)",
                         bf.x[i], dg[nn * 4 + 1], dg[nn * 4 + 2]);
                rr.message = buf;
            }
        }
        hist_x.push_back(bf.x[i]);
        if (hist_x.size() > 3) hist_x.erase(hist_x.begin());
        std::vector<int> keep;
        for (int k : alive)
            if (res[k].ok) keep.push_back(k);
        alive.swap(keep);
    }
    return res;
}

// ------------------------------------------------------ local LST tracking
PSEResult Solver::lst_track(const Mode& m, int i0, int i1, double c_guess) {
    if (i1 < 0) i1 = bf.nx - 1;
    const int ny = bf.ny, n = ny * bf.nv;
    PSEResult res;
    res.mode = m;
    auto f = lst_batch(i0, {m}, c_guess);
    if (!f[0].found) {
        res.ok = false;
        res.message = "no discrete mode found at the initial station";
        return res;
    }
    cplx a = f[0].alpha, prev = a;
    std::vector<cplx> v = f[0].v;
    double ff = f[0].far_fraction, pw = f[0].p_wall, N = 0.0;
    double om = 2 * PI * m.f_hz;
    for (int i = i0; i <= i1; ++i) {
        double ue = bf.edge.at("u_e")[i];
        if (i > i0) {
            poke();
            StationData sd = prepare(i, false);
            upload(sd, false);
            std::vector<double> b, by, bx;
            spanwise(i, m, b, by, bx);
            cplx an;
            std::vector<cplx> vn(n);
            double dg[8];
            int r = pse_lst_newton(h, 1, &om, b.data(), by.data(), (double*)&a,
                                   (double*)v.data(), ue, 1e-9, 30, 1e-6, (double*)&an,
                                   (double*)vn.data(), dg);
            if (r != 0 || dg[0] < 0.5 || dg[1] < 0.5) {
                res.ok = false;
                char buf[120];
                snprintf(buf, sizeof buf, "LST tracking lost the mode at x=%g", bf.x[i]);
                res.message = buf;
                break;
            }
            a = an;
            v.swap(vn);
            ff = dg[3];
            pw = dg[4];
            N += -0.5 * (a.imag() + prev.imag()) * (bf.x[i] - bf.x[i - 1]);
        }
        res.x.push_back(bf.x[i]); res.alpha.push_back(a); res.sigma.push_back(-a.imag());
        res.N.push_back(N); res.N_alpha.push_back(N); res.amplitude.push_back(1.0);
        res.c_phase.push_back(om / a.real() / ue);
        res.far_fraction.push_back(ff); res.p_wall.push_back(pw);
        prev = a;
    }
    return res;
}

}  // namespace pse
