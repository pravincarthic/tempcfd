// Host numerics replacing numpy/scipy pieces used by the reference:
// Fornberg weights, the stretched wall-normal grid, B-spline interpolation
// (scipy make_interp_spline, not-a-knot), banded LU, Brent's method, an
// adaptive Dormand-Prince 5(4) integrator with event location, and numpy's
// interp / gradient / trapezoid conventions.
#pragma once
#include <vector>
#include <functional>
#include <cstddef>
#include <cmath>

namespace pse {

using Vec = std::vector<double>;

// ------------------------------------------------------------------ grid
void fornberg(double z, const double* x, int n, int m, std::vector<double>& c);
struct Grid {
    int ny = 0;
    double y_max = 0, y_half = 0;
    Vec y, w;           // nodes, trapezoid weights
    Vec D1, D2;         // dense ny x ny (row major)
    void build(int ny, double y_max, double y_half, int fd_order = 4);
    double d1(int j, int k) const { return D1[(size_t)j * ny + k]; }
    double d2(int j, int k) const { return D2[(size_t)j * ny + k]; }
};

// ---------------------------------------------------------- B-splines
struct BSpline {
    int k = 0;
    Vec t, c;
    void interpolate(const Vec& x, const Vec& y, int k);
    double operator()(double x, int nu = 0) const;
};

// ---------------------------------------------------------- band solve
// general banded matrix, kl sub- and ku super-diagonals, partial pivoting
struct BandLU {
    int n = 0, kl = 0, ku = 0, ld = 0;
    Vec a;               // (2 kl + ku + 1) x n, LAPACK gb layout
    std::vector<int> piv;
    void init(int n, int kl, int ku);
    double& at(int i, int j) { return a[(size_t)(kl + ku + i - j) + (size_t)j * ld]; }
    int factor();
    void solve(double* b) const;
};

// ---------------------------------------------------------- 1-D tools
double brent(const std::function<double(double)>& f, double a, double b,
             double xtol = 2e-12, double rtol = 8.881784197001252e-16, int maxit = 200);
double interp(double x, const Vec& xp, const Vec& fp,
              double left = NAN, double right = NAN);
Vec gradient(const Vec& f, const Vec& x);            // numpy.gradient, edge_order 1
double trapz(const double* f, const double* x, int n);
Vec cumtrapz0(const Vec& f, const Vec& x);           // with leading 0
Vec linspace(double a, double b, int n);

// ------------------------------------------------------------ ODEs
// Dormand-Prince 5(4) with dense output and a terminal event g(t, y) = 0
// crossed with the given direction (+1: increasing).
struct OdeResult {
    bool event = false;
    double t_event = 0;
    Vec y_event, y_end;
    double t_end = 0;
};
OdeResult rk45(const std::function<void(double, const double*, double*)>& f,
               double t0, double t1, const Vec& y0, double rtol, double atol,
               const std::function<double(double, const double*)>& event = nullptr,
               int direction = 0);

}  // namespace pse
