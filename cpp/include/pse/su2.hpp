// SU2-NEMO solution ingestion.  Port of pse/su2 (mesh, restart, extract,
// su2_baseflow): native .su2 mesh markers, restart CSV / binary, ILES time
// averaging, 3-D -> meridional projection, Delaunay-linear sampling along
// smoothed wall normals.
#pragma once
#include "baseflow.hpp"
#include <map>
#include <string>
#include <vector>

namespace pse {

struct SU2Mesh {
    int ndim = 0;
    std::vector<double> pts;                          // npts x ndim
    std::map<std::string, std::vector<std::vector<int>>> markers;
    explicit SU2Mesh(const std::string& path);
    std::vector<int> marker_nodes(const std::vector<std::string>& tags) const;
};

using Fields = std::map<std::string, std::vector<double>>;
Fields read_csv(const std::string& path);
Fields read_binary(const std::string& path);
Fields read_solution(const std::string& path);
void write_csv(const std::string& path, const Fields& f, const std::vector<std::string>& order);
void write_binary(const std::string& path, const Fields& f, const std::vector<std::string>& order);
std::vector<std::string> expand(const std::vector<std::string>& specs);

// ------------------------------------------------- 2-D Delaunay + sampling
struct Delaunay2 {
    std::vector<double> x, y;                         // points
    std::vector<int> tv, tn;                          // triangles: 3 vertices, 3 neighbours
    void build(const std::vector<double>& px, const std::vector<double>& py);
    int find(double px, double py, int start = -1) const;   // -1 outside
    int ntri() const { return (int)tv.size() / 3; }
};

// scipy.interpolate.make_smoothing_spline (GCV when lam < 0)
BSpline smoothing_spline(const Vec& x, const Vec& y, double lam = -1.0);

struct WallCurve { Vec s, x, y, nx, ny, tx, ty, kappa; };

class SU2Solution {
  public:
    SU2Solution(const Gas& g, const std::vector<std::string>& files, const SU2Mesh* mesh,
                const std::vector<std::string>& species_order, const std::string& plane,
                const std::string& average, double merge_tol = 1e-9, bool quiet = true);
    const Gas& gas;
    const SU2Mesh* mesh;
    std::vector<std::string> files;
    std::string plane;
    std::vector<double> pa, pb;                       // projected points
    std::vector<double> fields;                       // [nv][npts]
    std::vector<int> inv;                             // raw point -> projected
    int npts = 0;
    Delaunay2 tri;
    WallCurve wall_curve(const std::vector<std::string>& markers, double lam = -1.0,
                         int n_out = 2000) const;
    // F [nv][np] at points (px, py)
    void sample(const Vec& px, const Vec& py, std::vector<double>& F) const;
};

struct SU2Options {
    std::vector<std::string> wall_markers = {"wall"};
    int ny = 201;
    double y_max = -1, y_half = -1, y_max_factor = 4.0, y_half_factor = 0.5;
    std::string plane = "axisym";
    bool axisymmetric = true;
    std::vector<std::string> species_order;
    std::string average = "primitive";
    int smooth = 1;
    double curve_smoothing = -1;                      // < 0: GCV
    int probe_ny = 600;
    bool quiet = true;
    double s0 = 0.0;
    std::string station_axis = "s";
};

BaseFlow su2_baseflow(const Gas& g, const std::vector<std::string>& solution,
                      const Vec& stations, const std::string& mesh_path,
                      const SU2Options& o);

}  // namespace pse
