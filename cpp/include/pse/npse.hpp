// Nonlinear PSE (harmonic balance in t and z).  Port of pse/npse.py.
#pragma once
#include "solver.hpp"
#include <map>
#include <utility>

namespace pse {

struct NPSEOptions {
    int M = 3, N = 0, pad = 2, nl_iter = 12;
    double nl_tol = 1e-6, relax = 1.0;
    bool mfd = true;
};

using MN = std::pair<int, int>;

struct NPSEResult {
    std::vector<double> x, nl_res;
    std::vector<int> iters;
    std::vector<MN> modes;
    double f0_hz = 0, beta0 = 0;
    std::map<MN, std::vector<cplx>> alpha;
    std::map<MN, std::vector<double>> u_max, T_max, p_wall, N;
};

class NPSESolver {
  public:
    NPSESolver(Solver& s, const NPSEOptions& o) : s(s), o(o) {}
    Solver& s;
    NPSEOptions o;
    std::vector<MN> mode_set() const;
    void grid_sizes(int& nt, int& nz) const;
    NPSEResult march(double f0_hz, double beta0, int n_az0,
                     const std::map<MN, double>& amplitudes, int i0 = 0, int i1 = -1,
                     double c_guess = 0.92);
};

}  // namespace pse
