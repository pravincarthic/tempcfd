// Base flow container, wall geometry metrics, atmosphere and shock
// relations, and the Levy-Lees similarity generator.  Port of
// pse/baseflow.py, pse/atmosphere.py, pse/gasdynamics.py.
#pragma once
#include "gas.hpp"
#include "flux.hpp"
#include "numerics.hpp"
#include <map>
#include <string>

namespace pse {

// ---------------------------------------------------------- atmosphere
struct Freestream { double z, T, p, rho, a, mu, U, Re_unit; };
Freestream us1976_freestream(double mach, double z_ft);

struct EdgeState { double M_e, T_e, p_e; };
void oblique_shock(double M1, double theta, double gamma, double& beta, double& M2,
                   double& pr, double& rr, double& Tr);
EdgeState cone_edge(double M1, double theta_c, double T1, double p1, double gamma = 1.4);
EdgeState wedge_edge(double M1, double theta, double T1, double p1, double gamma = 1.4);

// ---------------------------------------------------------- geometry
struct WallGeometry {
    Vec s, xw, yw, nx, ny, kappa;
    bool axisymmetric = false;
    static WallGeometry straight(const Vec& s, double angle, bool axisym);
    // metric at station i for wall-normal distances y; r empty if planar
    void metric(int i, const Vec& y, std::vector<MetricPt>& m, Vec& r) const;
};

// ---------------------------------------------------------- base flow
struct BaseFlow {
    Vec x;
    Grid grid;
    Gas gas;
    WallGeometry geo;
    int nx = 0, ny = 0, nv = 0;
    std::vector<double> q, qx, qy, qz;      // [nx][nv][ny]
    std::map<std::string, Vec> edge;
    double* Q(int i) { return &q[(size_t)i * nv * ny]; }
    const double* Q(int i) const { return &q[(size_t)i * nv * ny]; }
    double& at(int i, int v, int j) { return q[((size_t)i * nv + v) * ny + j]; }
    double at(int i, int v, int j) const { return q[((size_t)i * nv + v) * ny + j]; }
    void finish();                      // derivatives + edge quantities
    void derivatives();
    void edge_quantities();
    void smooth(int n_pass);
    double second_mode_frequency(int i) const;
};

struct SimilarityOptions {
    double Tw = 1000.0;
    bool adiabatic = false;
    bool cone = true;
    double theta_c = 0.0;
    int ny = 161;
    double y_max = -1, y_half = -1;
    double eta_max = 12.0;
    int n_eta = 401;
    bool axisymmetric_metric = true;
};
BaseFlow similarity_baseflow(const Gas& gas, const Vec& x, double Me, double Te, double pe,
                             const Vec& Y, const SimilarityOptions& opt);

// thermal-equilibrium temperature for a frozen composition and enthalpy
double T_from_h(const Gas& g, const double* Y, double h, double T0);
// (rho e, rho e_ve) -> (T, Tve)
void temperatures(const Gas& g, const double* rs, double rE_int, double rEve, double& T,
                  double& Tv);

}  // namespace pse
