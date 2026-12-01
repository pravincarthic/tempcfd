// LST / LPSE driver on the batched kernels.  Port of pse/pse.py,
// pse/native.py, pse/bcs.py (boundary rows in node-offset form) and the
// station preparation of pse/operators.py.
#pragma once
#include "baseflow.hpp"
#include <complex>
#include <string>
#include <vector>

namespace pse {

using cplx = std::complex<double>;

struct WallBC {
    std::string thermal = "isothermal", vibrational = "isothermal",
                catalytic = "noncatalytic";
};

struct PSEOptions {
    double alpha_tol = 1e-8;
    int alpha_iter = 20;
    int order = 2;
    bool nonparallel = true;
    std::string far = "asymptotic";
    double stabilize = 0.0;
    bool mixed = true;
    double species_floor = 1e-12;
    double trace_threshold = 1e-6;
    double min_step_factor = 1.0;
    std::string energy_norm = "kinetic";
    bool store_modes = false;
};

struct Mode {
    double f_hz = 0, beta = 0;
    int n_az = -1;          // -1: planar beta
};

struct PSEResult {
    Mode mode;
    std::vector<double> x, sigma, N, N_alpha, amplitude, c_phase, far_fraction, p_wall;
    std::vector<cplx> alpha;
    std::vector<std::vector<cplx>> modes;
    bool ok = true;
    std::string message;
};

// per-station inputs of the kernels
struct StationData {
    std::vector<double> q;       // floored state [nv][ny]
    std::vector<double> J, Jy, Jx, Pn, Bw, qref, w2, Tmap, col, dpdq, rho;
    std::vector<int> active;
    int kc = 0, ke = 0, keep = 0;
    double ue = 0, Te = 0;
};

// Jacobians of stations i = rank, rank + nranks, ... into J
// [nx][17][ny][nv][nv] (OpenMP or one CUDA kernel)
void compute_jacobian_store(const BaseFlow& bf, const Model& md, double floor, double* J,
                            int rank = 0, int nranks = 1);

// called between stations / iterations (MPI progress for the scheduler)
extern void (*progress_hook)();
inline void poke() { if (progress_hook) progress_hook(); }

class Solver {
  public:
    Solver(const BaseFlow& bf, const Model& md, const WallBC& bc, const PSEOptions& opt,
           int batch = 32, int local_rank = 0, int krylov = 60);
    ~Solver();
    const BaseFlow& bf;
    Model md;
    WallBC bc;
    PSEOptions opt;
    int bmax, krylov;
    void* h = nullptr;
    const double* Jstore = nullptr;      // [nx][17][ny][nv][nv]
    std::vector<double> Jown;
    std::vector<double> d1off, d2off;    // [ny][9]

    void build_store();                  // private copy
    void use_store(const double* J) { Jstore = J; }
    size_t store_size() const;
    void station_q(int i, std::vector<double>& q) const;
    StationData prepare(int i, bool nonparallel) const;
    void upload(const StationData& sd, bool nonparallel);
    void spanwise(int i, const Mode& m, std::vector<double>& b, std::vector<double>& by,
                  std::vector<double>& bx) const;
    double inner(const cplx* a, const cplx* b, const std::vector<double>& w2) const;
    double energy(const cplx* v, const std::vector<double>& q) const;

    struct Start { bool found = false; cplx alpha; std::vector<cplx> v; double far_fraction = 0, p_wall = 0; bool converged = false; };
    std::vector<Start> lst_batch(int i0, const std::vector<Mode>& modes, double c_guess = 0.92);
    std::vector<PSEResult> march(const std::vector<Mode>& modes, int i0 = 0, int i1 = -1,
                                 double c_guess = 0.92, bool mode_check = true);
    PSEResult lst_track(const Mode& m, int i0 = 0, int i1 = -1, double c_guess = 0.92);
};

}  // namespace pse
