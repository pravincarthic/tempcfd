#include "pse/numerics.hpp"
#include <cmath>
#include <algorithm>
#include <stdexcept>

namespace pse {

// ------------------------------------------------------------- Fornberg
void fornberg(double z, const double* x, int np, int m, std::vector<double>& c) {
    const int n = np - 1;
    c.assign((size_t)(n + 1) * (m + 1), 0.0);
    auto C_ = [&](int i, int k) -> double& { return c[(size_t)i * (m + 1) + k]; };
    double c1 = 1.0, c4 = x[0] - z;
    C_(0, 0) = 1.0;
    for (int i = 1; i <= n; ++i) {
        int mn = std::min(i, m);
        double c2 = 1.0, c5 = c4;
        c4 = x[i] - z;
        for (int j = 0; j < i; ++j) {
            double c3 = x[i] - x[j];
            c2 *= c3;
            if (j == i - 1) {
                for (int k = mn; k > 0; --k) C_(i, k) = c1 * (k * C_(i - 1, k - 1) - c5 * C_(i - 1, k)) / c2;
                C_(i, 0) = -c1 * c5 * C_(i - 1, 0) / c2;
            }
            for (int k = mn; k > 0; --k) C_(j, k) = (c4 * C_(j, k) - k * C_(j, k - 1)) / c3;
            C_(j, 0) = c4 * C_(j, 0) / c3;
        }
        c1 = c2;
    }
}

void Grid::build(int ny_, double ymax, double yhalf, int order) {
    if (yhalf >= 0.5 * ymax) throw std::runtime_error("y_half must be < y_max/2");
    ny = ny_; y_max = ymax; y_half = yhalf;
    double a = yhalf * ymax / (ymax - 2.0 * yhalf), b = 1.0 + a / ymax;
    y.resize(ny);
    for (int j = 0; j < ny; ++j) {
        double eta = (double)j / (ny - 1);
        y[j] = a * eta / (b - eta);
    }
    D1.assign((size_t)ny * ny, 0.0);
    D2.assign((size_t)ny * ny, 0.0);
    int wdt = order + 1, half = wdt / 2;
    std::vector<double> c;
    for (int j = 0; j < ny; ++j) {
        int s = std::min(std::max(j - half, 0), ny - wdt);
        fornberg(y[j], &y[s], wdt, 2, c);
        for (int q = 0; q < wdt; ++q) {
            D1[(size_t)j * ny + s + q] = c[(size_t)q * 3 + 1];
            D2[(size_t)j * ny + s + q] = c[(size_t)q * 3 + 2];
        }
    }
    w.assign(ny, 0.0);
    w[0] = 0.5 * (y[1] - y[0]);
    w[ny - 1] = 0.5 * (y[ny - 1] - y[ny - 2]);
    for (int j = 1; j < ny - 1; ++j) w[j] = 0.5 * (y[j + 1] - y[j - 1]);
}

// ---------------------------------------------------------- B-splines
static int find_span(const Vec& t, int k, int nc, double x) {
    // interval index l with t[l] <= x < t[l+1], k <= l <= nc - 1 (scipy)
    int lo = k, hi = nc;
    if (x >= t[nc]) return nc - 1;
    if (x <= t[k]) return k;
    while (hi - lo > 1) {
        int mid = (lo + hi) / 2;
        if (x < t[mid]) hi = mid; else lo = mid;
    }
    return lo;
}
static void basis(const Vec& t, int k, int l, double x, double* N) {
    // de Boor-Cox: the k+1 non-zero basis functions on span l
    double left[16], right[16];
    N[0] = 1.0;
    for (int j = 1; j <= k; ++j) {
        left[j] = x - t[l + 1 - j];
        right[j] = t[l + j] - x;
        double saved = 0.0;
        for (int r = 0; r < j; ++r) {
            double tmp = N[r] / (right[r + 1] + left[j - r]);
            N[r] = saved + right[r + 1] * tmp;
            saved = left[j - r] * tmp;
        }
        N[j] = saved;
    }
}

void BSpline::interpolate(const Vec& x, const Vec& y, int k_) {
    k = k_;
    const int n = (int)x.size();
    const int m = (k - 1) / 2;
    t.clear();
    for (int i = 0; i <= k; ++i) t.push_back(x[0]);
    for (int i = m + 1; i < n - m - 1; ++i) t.push_back(x[i]);
    for (int i = 0; i <= k; ++i) t.push_back(x[n - 1]);
    const int nc = (int)t.size() - k - 1;
    if (nc != n) throw std::runtime_error("not-a-knot knot count");
    BandLU lu;
    lu.init(n, k, k);
    double N[16];
    for (int i = 0; i < n; ++i) {
        int l = find_span(t, k, nc, x[i]);
        basis(t, k, l, x[i], N);
        for (int r = 0; r <= k; ++r) {
            int col = l - k + r;
            if (std::abs(col - i) > k) throw std::runtime_error("bandwidth");
            lu.at(i, col) += N[r];
        }
    }
    if (lu.factor()) throw std::runtime_error("singular spline collocation");
    c = y;
    lu.solve(c.data());
}

double BSpline::operator()(double x, int nu) const {
    const int nc = (int)t.size() - k - 1;
    int l = find_span(t, k, nc, x);
    // derivative by differentiating the coefficients
    std::vector<double> d(c.begin() + (l - k), c.begin() + (l + 1));
    int kk = k;
    for (int r = 1; r <= nu; ++r) {
        for (int j = kk; j >= r; --j) {
            int i = l - k + j;
            double den = t[i + k + 1 - r] - t[i];
            d[j] = den != 0.0 ? (k + 1 - r) * (d[j] - d[j - 1]) / den : 0.0;
        }
    }
    if (nu > k) return 0.0;
    double N[16];
    int deg = k - nu;
    // basis of degree deg on span l
    {
        double left[16], right[16];
        N[0] = 1.0;
        for (int j = 1; j <= deg; ++j) {
            left[j] = x - t[l + 1 - j];
            right[j] = t[l + j] - x;
            double saved = 0.0;
            for (int r = 0; r < j; ++r) {
                double tmp = N[r] / (right[r + 1] + left[j - r]);
                N[r] = saved + right[r + 1] * tmp;
                saved = left[j - r] * tmp;
            }
            N[j] = saved;
        }
    }
    double s = 0.0;
    for (int r = 0; r <= deg; ++r) s += d[nu + r] * N[r];
    return s;
}

// ------------------------------------------------------------ band LU
void BandLU::init(int n_, int kl_, int ku_) {
    n = n_; kl = kl_; ku = ku_; ld = 2 * kl + ku + 1;
    a.assign((size_t)ld * n, 0.0);
    piv.assign(n, 0);
}
int BandLU::factor() {
    // unblocked gbtf2
    int kv = ku + kl;
    for (int j = 0; j < n; ++j) {
        int km = std::min(kl, n - 1 - j);
        int p = 0;
        double best = -1.0;
        for (int i = 0; i <= km; ++i) {
            double v = std::fabs(a[(size_t)(kv + i) + (size_t)j * ld]);
            if (v > best) { best = v; p = i; }
        }
        piv[j] = j + p;
        if (best == 0.0) return 1;
        int ju = std::min(n - 1, j + ku + p);
        if (p != 0)
            for (int c = j; c <= ju; ++c) {
                int r1 = kv + j - c, r2 = kv + j + p - c;
                std::swap(a[(size_t)r1 + (size_t)c * ld], a[(size_t)r2 + (size_t)c * ld]);
            }
        double pv = a[(size_t)kv + (size_t)j * ld];
        for (int i = 1; i <= km; ++i) a[(size_t)(kv + i) + (size_t)j * ld] /= pv;
        for (int c = j + 1; c <= ju; ++c) {
            double ajc = a[(size_t)(kv + j - c) + (size_t)c * ld];
            if (ajc == 0.0) continue;
            for (int i = 1; i <= km; ++i)
                a[(size_t)(kv + j + i - c) + (size_t)c * ld] -= a[(size_t)(kv + i) + (size_t)j * ld] * ajc;
        }
    }
    return 0;
}
void BandLU::solve(double* b) const {
    int kv = ku + kl;
    for (int j = 0; j < n; ++j) {
        int km = std::min(kl, n - 1 - j);
        if (piv[j] != j) std::swap(b[j], b[piv[j]]);
        for (int i = 1; i <= km; ++i) b[j + i] -= a[(size_t)(kv + i) + (size_t)j * ld] * b[j];
    }
    for (int j = n - 1; j >= 0; --j) {
        b[j] /= a[(size_t)kv + (size_t)j * ld];
        int top = std::max(0, j - kv);
        for (int i = top; i < j; ++i) b[i] -= a[(size_t)(kv + i - j) + (size_t)j * ld] * b[j];
    }
}

// ---------------------------------------------------------------- Brent
double brent(const std::function<double(double)>& f, double xa, double xb,
             double xtol, double rtol, int maxit) {
    // scipy.optimize.brentq (Brent 1973, as in scipy's brentq.c)
    double xpre = xa, xcur = xb, xblk = 0.0, fblk = 0.0, spre = 0.0, scur = 0.0;
    double fpre = f(xpre), fcur = f(xcur);
    if (fpre * fcur > 0) throw std::runtime_error("brent: no sign change");
    if (fpre == 0) return xpre;
    if (fcur == 0) return xcur;
    for (int i = 0; i < maxit; ++i) {
        if (fpre != 0 && fcur != 0 && (std::signbit(fpre) != std::signbit(fcur))) {
            xblk = xpre; fblk = fpre; spre = scur = xcur - xpre;
        }
        if (std::fabs(fblk) < std::fabs(fcur)) {
            xpre = xcur; xcur = xblk; xblk = xpre;
            fpre = fcur; fcur = fblk; fblk = fpre;
        }
        double delta = (xtol + rtol * std::fabs(xcur)) / 2;
        double sbis = (xblk - xcur) / 2;
        if (fcur == 0 || std::fabs(sbis) < delta) return xcur;
        if (std::fabs(spre) > delta && std::fabs(fcur) < std::fabs(fpre)) {
            double stry;
            if (xpre == xblk) stry = -fcur * (xcur - xpre) / (fcur - fpre);
            else {
                double dpre = (fpre - fcur) / (xpre - xcur);
                double dblk = (fblk - fcur) / (xblk - xcur);
                stry = -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre));
            }
            if (2 * std::fabs(stry) < std::min(std::fabs(spre), 3 * std::fabs(sbis) - delta)) {
                spre = scur; scur = stry;
            } else { spre = sbis; scur = sbis; }
        } else { spre = sbis; scur = sbis; }
        xpre = xcur; fpre = fcur;
        if (std::fabs(scur) > delta) xcur += scur;
        else xcur += (sbis > 0 ? delta : -delta);
        fcur = f(xcur);
    }
    return xcur;
}

double interp(double x, const Vec& xp, const Vec& fp, double left, double right) {
    const size_t n = xp.size();
    if (x < xp[0]) return std::isnan(left) ? fp[0] : left;
    if (x > xp[n - 1]) return std::isnan(right) ? fp[n - 1] : right;
    if (x == xp[n - 1]) return fp[n - 1];
    size_t k = std::upper_bound(xp.begin(), xp.end(), x) - xp.begin() - 1;
    double s = (x - xp[k]) / (xp[k + 1] - xp[k]);
    return fp[k] + s * (fp[k + 1] - fp[k]);
}

Vec gradient(const Vec& f, const Vec& x) {
    const size_t n = f.size();
    Vec g(n, 0.0);
    if (n < 2) return g;
    g[0] = (f[1] - f[0]) / (x[1] - x[0]);
    g[n - 1] = (f[n - 1] - f[n - 2]) / (x[n - 1] - x[n - 2]);
    for (size_t i = 1; i + 1 < n; ++i) {
        double h1 = x[i] - x[i - 1], h2 = x[i + 1] - x[i];
        g[i] = (h1 * h1 * f[i + 1] - h2 * h2 * f[i - 1] + (h2 * h2 - h1 * h1) * f[i]) /
               (h1 * h2 * (h1 + h2));
    }
    return g;
}

double trapz(const double* f, const double* x, int n) {
    double s = 0.0;
    for (int i = 0; i + 1 < n; ++i) s += 0.5 * (f[i] + f[i + 1]) * (x[i + 1] - x[i]);
    return s;
}
Vec cumtrapz0(const Vec& f, const Vec& x) {
    Vec o(f.size(), 0.0);
    for (size_t i = 1; i < f.size(); ++i) o[i] = o[i - 1] + 0.5 * (f[i] + f[i - 1]) * (x[i] - x[i - 1]);
    return o;
}
Vec linspace(double a, double b, int n) {
    Vec v(n);
    for (int i = 0; i < n; ++i) v[i] = n > 1 ? a + (b - a) * i / (n - 1) : a;
    if (n > 1) v[n - 1] = b;
    return v;
}

// ----------------------------------------------------- Dormand-Prince
OdeResult rk45(const std::function<void(double, const double*, double*)>& f,
               double t0, double t1, const Vec& y0, double rtol, double atol,
               const std::function<double(double, const double*)>& event,
               int direction) {
    static const double c2 = 1. / 5, c3 = 3. / 10, c4 = 4. / 5, c5 = 8. / 9;
    static const double a21 = 1. / 5, a31 = 3. / 40, a32 = 9. / 40, a41 = 44. / 45,
                        a42 = -56. / 15, a43 = 32. / 9, a51 = 19372. / 6561,
                        a52 = -25360. / 2187, a53 = 64448. / 6561, a54 = -212. / 729,
                        a61 = 9017. / 3168, a62 = -355. / 33, a63 = 46732. / 5247,
                        a64 = 49. / 176, a65 = -5103. / 18656, a71 = 35. / 384,
                        a73 = 500. / 1113, a74 = 125. / 192, a75 = -2187. / 6784,
                        a76 = 11. / 84;
    static const double e1 = 71. / 57600, e3 = -71. / 16695, e4 = 71. / 1920,
                        e5 = -17253. / 339200, e6 = 22. / 525, e7 = -1. / 40;
    const int n = (int)y0.size();
    const double dir = t1 > t0 ? 1.0 : -1.0;
    Vec y = y0, k1(n), k2(n), k3(n), k4(n), k5(n), k6(n), k7(n), yt(n), yn(n);
    f(t0, y.data(), k1.data());
    double t = t0;
    double h = 1e-3 * std::fabs(t1 - t0);
    {
        double d0 = 0, d1 = 0;
        for (int i = 0; i < n; ++i) {
            double sc = atol + rtol * std::fabs(y[i]);
            d0 += (y[i] / sc) * (y[i] / sc);
            d1 += (k1[i] / sc) * (k1[i] / sc);
        }
        d0 = std::sqrt(d0 / n); d1 = std::sqrt(d1 / n);
        h = (d0 < 1e-5 || d1 < 1e-5) ? 1e-6 : 0.01 * d0 / d1;
        h = std::min(h, std::fabs(t1 - t0));
    }
    OdeResult res;
    double gprev = event ? event(t, y.data()) : 0.0;
    for (int it = 0; it < 1000000; ++it) {
        if (dir * (t - t1) >= 0) break;
        if (dir * (t + dir * h - t1) > 0) h = std::fabs(t1 - t);
        double hs = dir * h;
        for (int i = 0; i < n; ++i) yt[i] = y[i] + hs * a21 * k1[i];
        f(t + c2 * hs, yt.data(), k2.data());
        for (int i = 0; i < n; ++i) yt[i] = y[i] + hs * (a31 * k1[i] + a32 * k2[i]);
        f(t + c3 * hs, yt.data(), k3.data());
        for (int i = 0; i < n; ++i) yt[i] = y[i] + hs * (a41 * k1[i] + a42 * k2[i] + a43 * k3[i]);
        f(t + c4 * hs, yt.data(), k4.data());
        for (int i = 0; i < n; ++i) yt[i] = y[i] + hs * (a51 * k1[i] + a52 * k2[i] + a53 * k3[i] + a54 * k4[i]);
        f(t + c5 * hs, yt.data(), k5.data());
        for (int i = 0; i < n; ++i) yt[i] = y[i] + hs * (a61 * k1[i] + a62 * k2[i] + a63 * k3[i] + a64 * k4[i] + a65 * k5[i]);
        f(t + hs, yt.data(), k6.data());
        for (int i = 0; i < n; ++i) yn[i] = y[i] + hs * (a71 * k1[i] + a73 * k3[i] + a74 * k4[i] + a75 * k5[i] + a76 * k6[i]);
        f(t + hs, yn.data(), k7.data());
        double err = 0.0;
        for (int i = 0; i < n; ++i) {
            double e = hs * (e1 * k1[i] + e3 * k3[i] + e4 * k4[i] + e5 * k5[i] + e6 * k6[i] + e7 * k7[i]);
            double sc = atol + rtol * std::max(std::fabs(y[i]), std::fabs(yn[i]));
            err += (e / sc) * (e / sc);
        }
        err = std::sqrt(err / n);
        if (err > 1.0) {
            h *= std::max(0.2, 0.9 * std::pow(err, -0.2));
            continue;
        }
        double tn = t + hs;
        if (event) {
            double gn = event(tn, yn.data());
            bool cross = (gprev < 0 && gn >= 0 && direction >= 0) ||
                         (gprev > 0 && gn <= 0 && direction <= 0);
            if (cross) {
                // locate on the quartic dense output (Hermite with k1, k7)
                auto yat = [&](double tt, Vec& out) {
                    double s = (tt - t) / hs;
                    for (int i = 0; i < n; ++i) {
                        double h00 = 2 * s * s * s - 3 * s * s + 1, h10 = s * s * s - 2 * s * s + s;
                        double h01 = -2 * s * s * s + 3 * s * s, h11 = s * s * s - s * s;
                        out[i] = h00 * y[i] + h10 * hs * k1[i] + h01 * yn[i] + h11 * hs * k7[i];
                    }
                };
                Vec ye(n);
                double te = brent([&](double tt) { yat(tt, ye); return event(tt, ye.data()); },
                                  t, tn, 1e-15, 4 * 2.220446049250313e-16);
                yat(te, ye);
                res.event = true;
                res.t_event = te;
                res.y_event = ye;
                res.y_end = ye;
                res.t_end = te;
                return res;
            }
            gprev = gn;
        }
        t = tn;
        y = yn;
        k1 = k7;
        h *= std::min(10.0, 0.9 * std::pow(std::max(err, 1e-10), -0.2));
    }
    res.y_end = y;
    res.t_end = t;
    return res;
}

}  // namespace pse
