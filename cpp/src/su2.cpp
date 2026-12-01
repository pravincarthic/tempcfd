// SU2 mesh / solution readers, Delaunay sampling, GCV smoothing splines.
#include "pse/su2.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <glob.h>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>

namespace pse {

// ================================================================ mesh
static std::string trim(const std::string& s) {
    size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
    return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}
static std::string upper(std::string s) {
    for (auto& c : s) c = (char)toupper(c);
    return s;
}
static std::vector<std::string> split_ws(const std::string& s) {
    std::istringstream is(s);
    std::vector<std::string> o;
    std::string t;
    while (is >> t) o.push_back(t);
    return o;
}

SU2Mesh::SU2Mesh(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open mesh " + path);
    std::vector<std::string> lines;
    std::string l;
    while (std::getline(f, l)) lines.push_back(l);
    const std::map<int, int> NODES = {{3, 2}, {5, 3}, {9, 4}, {10, 4}, {12, 8}, {13, 6}, {14, 5}};
    size_t i = 0, n = lines.size();
    bool have_pts = false;
    auto kv = [](const std::string& line, std::string& k, std::string& v) {
        size_t e = line.find('=');
        k = upper(trim(line.substr(0, e)));
        v = trim(line.substr(e + 1));
    };
    while (i < n) {
        std::string line = trim(lines[i].substr(0, lines[i].find('%')));
        ++i;
        if (line.empty() || line.find('=') == std::string::npos) continue;
        std::string key, val;
        kv(line, key, val);
        if (key == "NDIME") ndim = std::stoi(val);
        else if (key == "NELEM") i += std::stol(split_ws(val)[0]);
        else if (key == "NPOIN") {
            long np = std::stol(split_ws(val)[0]);
            pts.assign((size_t)np * ndim, 0.0);
            long k = 0;
            while (k < np) {
                auto t = split_ws(lines[i++]);
                if (t.empty()) continue;
                for (int d = 0; d < ndim; ++d) pts[(size_t)k * ndim + d] = std::stod(t[d]);
                ++k;
            }
            have_pts = true;
        } else if (key == "MARKER_TAG") {
            std::string tag = val, k2, v2;
            kv(trim(lines[i].substr(0, lines[i].find('%'))), k2, v2);
            ++i;
            if (k2 != "MARKER_ELEMS")
                throw std::runtime_error("MARKER_ELEMS expected after MARKER_TAG " + tag);
            long ne = std::stol(v2), k = 0;
            auto& el = markers[tag];
            while (k < ne) {
                auto t = split_ws(lines[i++]);
                if (t.empty()) continue;
                int nn = NODES.at(std::stoi(t[0]));
                std::vector<int> e(nn);
                for (int q = 0; q < nn; ++q) e[q] = std::stoi(t[1 + q]);
                el.push_back(e);
                ++k;
            }
        } else if (key == "NZONE" && std::stoi(val) > 1)
            throw std::runtime_error("multi-zone meshes are not supported");
    }
    if (!have_pts) throw std::runtime_error("no NPOIN section in " + path);
}

std::vector<int> SU2Mesh::marker_nodes(const std::vector<std::string>& tags) const {
    std::vector<int> ids;
    for (auto& t : tags) {
        auto it = markers.find(t);
        if (it == markers.end()) {
            std::string have;
            for (auto& kv : markers) have += (have.empty() ? "" : ", ") + kv.first;
            throw std::runtime_error("marker '" + t + "' not in mesh (have " + have + ")");
        }
        for (auto& e : it->second) ids.insert(ids.end(), e.begin(), e.end());
    }
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    return ids;
}

// ============================================================ solutions
static const int MAGIC = 535532, NAME_LEN = 33;

Fields read_csv(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::string header;
    std::getline(f, header);
    std::vector<std::string> names;
    {
        std::stringstream ss(header);
        std::string t;
        while (std::getline(ss, t, ',')) {
            t = trim(t);
            if (!t.empty() && t.front() == '"') t = t.substr(1);
            if (!t.empty() && t.back() == '"') t.pop_back();
            names.push_back(t);
        }
    }
    std::vector<std::vector<double>> cols(names.size());
    std::string l;
    while (std::getline(f, l)) {
        if (trim(l).empty()) continue;
        const char* p = l.c_str();
        for (size_t k = 0; k < names.size(); ++k) {
            char* e;
            double v = strtod(p, &e);
            cols[k].push_back(v);
            p = e;
            while (*p == ',' || *p == ' ' || *p == '\t') ++p;
        }
    }
    Fields out;
    for (size_t k = 0; k < names.size(); ++k) out[names[k]] = cols[k];
    auto it = out.find("PointID");
    if (it != out.end()) {
        std::vector<size_t> ord(it->second.size());
        std::iota(ord.begin(), ord.end(), 0);
        const auto& id = it->second;
        std::stable_sort(ord.begin(), ord.end(),
                         [&](size_t a, size_t b) { return (int64_t)id[a] < (int64_t)id[b]; });
        for (auto& kv : out) {
            std::vector<double> v(ord.size());
            for (size_t k = 0; k < ord.size(); ++k) v[k] = kv.second[ord[k]];
            kv.second.swap(v);
        }
    }
    return out;
}

Fields read_binary(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    int32_t head[5] = {0, 0, 0, 0, 0};
    size_t nh = fread(head, 4, 5, f);
    if (nh < 3 || head[0] != MAGIC) {
        fclose(f);
        throw std::runtime_error(path + " is not an SU2 binary restart");
    }
    int nvar = head[1], np = head[2];
    int ds = (head[3] == 4 || head[3] == 8) ? head[3] : 8;
    std::vector<char> raw((size_t)nvar * NAME_LEN);
    if (fread(raw.data(), 1, raw.size(), f) != raw.size()) { fclose(f); throw std::runtime_error("short file"); }
    std::vector<std::string> names(nvar);
    for (int k = 0; k < nvar; ++k) names[k] = trim(std::string(raw.data() + (size_t)k * NAME_LEN, strnlen(raw.data() + (size_t)k * NAME_LEN, NAME_LEN)));
    Fields out;
    std::vector<double> data((size_t)nvar * np);
    if (ds == 8) {
        size_t r = fread(data.data(), 8, data.size(), f);
        data.resize(r);
    } else {
        std::vector<float> fl(data.size());
        size_t r = fread(fl.data(), 4, fl.size(), f);
        for (size_t k = 0; k < r; ++k) data[k] = fl[k];
    }
    fclose(f);
    for (int k = 0; k < nvar; ++k) {
        auto& v = out[names[k]];
        v.resize(np);
        for (int p = 0; p < np; ++p) v[p] = data[(size_t)p * nvar + k];
    }
    return out;
}

Fields read_solution(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    int32_t m = 0;
    size_t r = fread(&m, 4, 1, f);
    fclose(f);
    return (r == 1 && m == MAGIC) ? read_binary(path) : read_csv(path);
}

void write_csv(const std::string& path, const Fields& fl, const std::vector<std::string>& order) {
    FILE* f = fopen(path.c_str(), "w");
    fprintf(f, "\"PointID\"");
    for (auto& k : order) fprintf(f, ",\"%s\"", k.c_str());
    fprintf(f, "\n");
    size_t n = fl.at(order[0]).size();
    for (size_t i = 0; i < n; ++i) {
        fprintf(f, "%zu, ", i);
        for (size_t k = 0; k < order.size(); ++k)
            fprintf(f, k ? ", %.15e" : "%.15e", fl.at(order[k])[i]);
        fprintf(f, "\n");
    }
    fclose(f);
}

void write_binary(const std::string& path, const Fields& fl, const std::vector<std::string>& order) {
    FILE* f = fopen(path.c_str(), "wb");
    size_t n = fl.at(order[0]).size();
    int32_t head[5] = {MAGIC, (int32_t)order.size(), (int32_t)n, 8, 0};
    fwrite(head, 4, 5, f);
    for (auto& k : order) {
        char buf[NAME_LEN] = {0};
        strncpy(buf, k.c_str(), NAME_LEN - 1);
        fwrite(buf, 1, NAME_LEN, f);
    }
    for (size_t i = 0; i < n; ++i)
        for (auto& k : order) fwrite(&fl.at(k)[i], 8, 1, f);
    fclose(f);
}

std::vector<std::string> expand(const std::vector<std::string>& specs) {
    std::vector<std::string> out;
    for (auto& s : specs) {
        glob_t g;
        std::vector<std::string> hits;
        if (glob(s.c_str(), 0, nullptr, &g) == 0)
            for (size_t k = 0; k < g.gl_pathc; ++k) hits.push_back(g.gl_pathv[k]);
        globfree(&g);
        std::sort(hits.begin(), hits.end());
        struct stat st;
        if (hits.empty() && stat(s.c_str(), &st) == 0) hits.push_back(s);
        if (hits.empty()) throw std::runtime_error("no SU2 solution file matches '" + s + "'");
        out.insert(out.end(), hits.begin(), hits.end());
    }
    return out;
}

// ============================================================ Delaunay
// Bowyer-Watson with filtered predicates (double, then __float128).
typedef __float128 qf;
static double orient(double ax, double ay, double bx, double by, double cx, double cy) {
    double l = (bx - ax) * (cy - ay), r = (by - ay) * (cx - ax), d = l - r;
    double bound = 3.3306690738754716e-16 * (std::fabs(l) + std::fabs(r));
    if (std::fabs(d) > bound) return d;
    qf L = ((qf)bx - ax) * ((qf)cy - ay), R = ((qf)by - ay) * ((qf)cx - ax);
    qf D = L - R;
    return D > 0 ? 1.0 : (D < 0 ? -1.0 : 0.0);
}
static double incircle(double ax, double ay, double bx, double by, double cx, double cy,
                       double dx, double dy) {
    double adx = ax - dx, ady = ay - dy, bdx = bx - dx, bdy = by - dy, cdx = cx - dx, cdy = cy - dy;
    double ab = adx * bdy - bdx * ady, bc = bdx * cdy - cdx * bdy, ca = cdx * ady - adx * cdy;
    double al = adx * adx + ady * ady, bl = bdx * bdx + bdy * bdy, cl = cdx * cdx + cdy * cdy;
    double det = al * bc + bl * ca + cl * ab;
    double perm = (std::fabs(bdx * cdy) + std::fabs(cdx * bdy)) * al +
                  (std::fabs(cdx * ady) + std::fabs(adx * cdy)) * bl +
                  (std::fabs(adx * bdy) + std::fabs(bdx * ady)) * cl;
    if (std::fabs(det) > 1.1102230246251577e-15 * perm) return det;
    qf Adx = (qf)ax - dx, Ady = (qf)ay - dy, Bdx = (qf)bx - dx, Bdy = (qf)by - dy,
       Cdx = (qf)cx - dx, Cdy = (qf)cy - dy;
    qf D = (Adx * Adx + Ady * Ady) * (Bdx * Cdy - Cdx * Bdy) +
           (Bdx * Bdx + Bdy * Bdy) * (Cdx * Ady - Adx * Cdy) +
           (Cdx * Cdx + Cdy * Cdy) * (Adx * Bdy - Bdx * Ady);
    return D > 0 ? 1.0 : (D < 0 ? -1.0 : 0.0);
}

void Delaunay2::build(const std::vector<double>& px, const std::vector<double>& py) {
    const int n = (int)px.size();
    double x0 = *std::min_element(px.begin(), px.end()), x1 = *std::max_element(px.begin(), px.end());
    double y0 = *std::min_element(py.begin(), py.end()), y1 = *std::max_element(py.begin(), py.end());
    double cx = 0.5 * (x0 + x1), cy = 0.5 * (y0 + y1), L = std::max(x1 - x0, y1 - y0) + 1e-300;
    x = px; y = py;
    x.push_back(cx - 2e4 * L); y.push_back(cy - 2e4 * L);
    x.push_back(cx + 2e4 * L); y.push_back(cy - 2e4 * L);
    x.push_back(cx); y.push_back(cy + 2e4 * L);
    tv = {n, n + 1, n + 2};
    tn = {-1, -1, -1};
    std::vector<char> dead(1, 0);
    std::vector<int> freel;
    // insertion order: cells of a coarse grid in a serpentine sweep
    std::vector<int> ord(n);
    std::iota(ord.begin(), ord.end(), 0);
    {
        int G = std::max(1, (int)std::sqrt(n / 4.0));
        auto cell = [&](int i) {
            int gx = std::min(G - 1, (int)((px[i] - x0) / (x1 - x0 + 1e-300) * G));
            int gy = std::min(G - 1, (int)((py[i] - y0) / (y1 - y0 + 1e-300) * G));
            return (long)gy * G + ((gy & 1) ? G - 1 - gx : gx);
        };
        std::vector<long> key(n);
        for (int i = 0; i < n; ++i) key[i] = cell(i);
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return key[a] < key[b]; });
    }
    int last = 0;
    std::vector<int> cav, stack, mark(1, -1);
    struct BE { int a, b, out; };
    std::vector<BE> bnd;
    auto incc = [&](int t, int p) {
        const int* v = &tv[3 * t];
        return incircle(x[v[0]], y[v[0]], x[v[1]], y[v[1]], x[v[2]], y[v[2]], x[p], y[p]) > 0;
    };
    for (int it = 0; it < n; ++it) {
        int p = ord[it];
        // locate (visibility walk)
        int t = last;
        for (int guard = 0; guard < 10 * (int)dead.size() + 100; ++guard) {
            const int* v = &tv[3 * t];
            int moved = -1;
            for (int e = 0; e < 3; ++e) {
                int a = v[(e + 1) % 3], b = v[(e + 2) % 3];
                if (orient(x[a], y[a], x[b], y[b], x[p], y[p]) < 0) { moved = tn[3 * t + e]; break; }
            }
            if (moved < 0) break;
            t = moved;
        }
        // duplicate point: skip
        {
            const int* v = &tv[3 * t];
            bool dup = false;
            for (int e = 0; e < 3; ++e) dup |= (x[v[e]] == x[p] && y[v[e]] == y[p]);
            if (dup) continue;
        }
        // cavity
        cav.clear(); stack.clear(); bnd.clear();
        stack.push_back(t);
        mark[t] = it;
        while (!stack.empty()) {
            int c = stack.back();
            stack.pop_back();
            cav.push_back(c);
            for (int e = 0; e < 3; ++e) {
                int nb = tn[3 * c + e];
                int a = tv[3 * c + (e + 1) % 3], b = tv[3 * c + (e + 2) % 3];
                if (nb >= 0 && mark[nb] == it) continue;
                if (nb >= 0 && (incc(nb, p) || orient(x[a], y[a], x[b], y[b], x[p], y[p]) <= 0)) {
                    mark[nb] = it;
                    stack.push_back(nb);
                }
            }
        }
        for (int c : cav)
            for (int e = 0; e < 3; ++e) {
                int nb = tn[3 * c + e];
                if (nb >= 0 && mark[nb] == it) continue;
                bnd.push_back({tv[3 * c + (e + 1) % 3], tv[3 * c + (e + 2) % 3], nb});
            }
        for (int c : cav) { dead[c] = 1; freel.push_back(c); }
        // new triangles (a, b, p); neighbour opposite p is the outer one
        std::map<int, int> from_a, to_b;
        std::vector<int> nt;
        for (auto& e : bnd) {
            int id;
            if (!freel.empty()) { id = freel.back(); freel.pop_back(); }
            else {
                id = (int)dead.size();
                dead.push_back(0); mark.push_back(-1);
                tv.resize(tv.size() + 3); tn.resize(tn.size() + 3);
            }
            dead[id] = 0;
            tv[3 * id] = e.a; tv[3 * id + 1] = e.b; tv[3 * id + 2] = p;
            tn[3 * id + 2] = e.out;
            if (e.out >= 0)
                for (int q = 0; q < 3; ++q) {
                    int a = tv[3 * e.out + (q + 1) % 3], b = tv[3 * e.out + (q + 2) % 3];
                    if (a == e.b && b == e.a) tn[3 * e.out + q] = id;
                }
            from_a[e.a] = id;
            to_b[e.b] = id;
            nt.push_back(id);
        }
        for (int id : nt) {
            int a = tv[3 * id], b = tv[3 * id + 1];
            // edge (b, p) opposite a: neighbour is the triangle starting at b
            tn[3 * id] = from_a.count(b) ? from_a[b] : -1;
            // edge (p, a) opposite b: neighbour is the triangle ending at a
            tn[3 * id + 1] = to_b.count(a) ? to_b[a] : -1;
        }
        last = nt.empty() ? last : nt[0];
    }
    // drop super-triangle triangles and compact
    std::vector<int> newid(dead.size(), -1);
    std::vector<int> v2, n2;
    int k = 0;
    for (size_t t = 0; t < dead.size(); ++t) {
        if (dead[t]) continue;
        const int* v = &tv[3 * t];
        if (v[0] >= n || v[1] >= n || v[2] >= n) continue;
        newid[t] = k++;
    }
    for (size_t t = 0; t < dead.size(); ++t) {
        if (newid[t] < 0) continue;
        for (int e = 0; e < 3; ++e) {
            v2.push_back(tv[3 * t + e]);
            int nb = tn[3 * t + e];
            n2.push_back(nb >= 0 ? newid[nb] : -1);
        }
    }
    tv.swap(v2);
    tn.swap(n2);
    x.resize(n);
    y.resize(n);
}

int Delaunay2::find(double px, double py, int start) const {
    if (tv.empty()) return -1;
    int t = start >= 0 ? start : 0;
    const int nt = ntri();
    for (int guard = 0; guard < 4 * nt + 100; ++guard) {
        const int* v = &tv[3 * t];
        int moved = -2;
        for (int e = 0; e < 3; ++e) {
            int a = v[(e + 1) % 3], b = v[(e + 2) % 3];
            if (orient(x[a], y[a], x[b], y[b], px, py) < 0) { moved = tn[3 * t + e]; break; }
        }
        if (moved == -2) return t;
        if (moved < 0) {
            // crossed the hull locally; fall back to a scan (hull may be
            // slightly non-convex after removing the super triangle)
            for (int q = 0; q < nt; ++q) {
                const int* w = &tv[3 * q];
                bool in = true;
                for (int e = 0; e < 3 && in; ++e) {
                    int a = w[(e + 1) % 3], b = w[(e + 2) % 3];
                    in = orient(x[a], y[a], x[b], y[b], px, py) >= 0;
                }
                if (in) return q;
            }
            return -1;
        }
        t = moved;
    }
    return -1;
}

// =================================================== smoothing splines
static void bspl_basis(const Vec& t, int k, double x, int l, double* N) {
    double left[8], right[8];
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

static Vec cdd(const double* x, int n) {
    Vec r(n);
    for (int i = 0; i < n; ++i) {
        double pp = 1.0;
        for (int k = 0; k < n; ++k)
            if (k != i) pp *= (x[i] - x[k]);
        r[i] = 1.0 / pp;
    }
    return r;
}

// banded (2, 2) general solve
static Vec solve_banded22(const std::vector<Vec>& ab, const Vec& y) {
    const int n = (int)y.size();
    BandLU lu;
    lu.init(n, 2, 2);
    for (int r = 0; r < 5; ++r)
        for (int j = 0; j < n; ++j) {
            int i = r - 2 + j;
            if (i >= 0 && i < n) lu.at(i, j) = ab[r][j];
        }
    lu.factor();
    Vec b = y;
    lu.solve(b.data());
    return b;
}

BSpline smoothing_spline(const Vec& x, const Vec& y, double lam) {
    const int n = (int)x.size();
    if (n <= 4) throw std::runtime_error("smoothing spline needs at least 5 points");
    for (int i = 1; i < n; ++i)
        if (x[i] - x[i - 1] <= 0) throw std::runtime_error("x should be an ascending array");
    Vec t(n + 6);
    for (int i = 0; i < 3; ++i) { t[i] = x[0]; t[n + 3 + i] = x[n - 1]; }
    for (int i = 0; i < n; ++i) t[3 + i] = x[i];
    const int nb = n + 2;   // basis functions
    // design matrix rows: nonzero columns l-3..l
    std::vector<int> span(n);
    std::vector<double> Nv((size_t)n * 4);
    for (int i = 0; i < n; ++i) {
        int l = 3;
        while (l < nb - 1 && t[l + 1] <= x[i]) ++l;
        span[i] = l;
        bspl_basis(t, 3, x[i], l, &Nv[(size_t)i * 4]);
    }
    auto Xb = [&](int i, int j) {
        if (i < 0) i += n;
        if (j < 0) j += nb;
        int o = j - (span[i] - 3);
        return (o >= 0 && o < 4) ? Nv[(size_t)i * 4 + o] : 0.0;
    };
    std::vector<Vec> X(5, Vec(n, 0.0)), wE(5, Vec(n, 0.0));
    for (int r = 1; r < 4; ++r)
        for (int k = 0; k < n - 4; ++k) X[r][2 + k] = Xb(r + k, 3 + k);
    X[1][1] = Xb(0, 0);
    X[2][0] = (x[2] + x[1] - 2 * x[0]) * Xb(0, 0);
    X[2][1] = Xb(1, 1) + Xb(1, 2);
    X[3][0] = (x[2] - x[0]) * Xb(1, 1);
    X[3][1] = Xb(2, 2);
    X[1][n - 2] = Xb(-3, -3);
    X[1][n - 1] = (x[n - 1] - x[n - 3]) * Xb(-2, -2);
    X[2][n - 2] = Xb(-2, -3) + Xb(-2, -2);
    X[2][n - 1] = (2 * x[n - 1] - x[n - 2] - x[n - 3]) * Xb(-1, -1);
    X[3][n - 2] = Xb(-1, -1);
    {
        Vec c = cdd(&x[0], 3);
        for (int r = 0; r < 3; ++r) wE[2 + r][0] = c[r];
        c = cdd(&x[0], 4);
        for (int r = 0; r < 4; ++r) wE[1 + r][1] = c[r];
        for (int j = 2; j < n - 2; ++j) {
            c = cdd(&x[j - 2], 5);
            for (int r = 0; r < 5; ++r) wE[r][j] = (x[j + 2] - x[j - 2]) * c[r];
        }
        c = cdd(&x[n - 4], 4);
        for (int r = 0; r < 4; ++r) wE[r][n - 2] = -c[r];
        c = cdd(&x[n - 3], 3);
        for (int r = 0; r < 3; ++r) wE[r][n - 1] = c[r];
        for (auto& row : wE)
            for (auto& v : row) v *= 6.0;
    }
    if (lam < 0) {
        // ------------------------------------------- GCV (w = 1)
        auto XtWY = [&](const std::vector<Vec>& A, const std::vector<Vec>& Yb) {
            std::vector<Vec> res(4, Vec(n, 0.0));
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < std::min(n - i, 4); ++j) {
                    double s = 0;
                    for (int r = j; r < 5; ++r) s += A[r][i] * Yb[r - j][i + j];
                    res[3 - j][i + j] = s;
                }
            return res;
        };
        std::vector<Vec> XtWX = XtWY(X, X), XtE = XtWY(X, wE);
        auto b_inv = [&](std::vector<Vec> U) {      // U holds A (upper band, 4 rows)
            // banded Cholesky A = U^T U (upper storage U[3 + i - j][j])
            auto at = [&](int i, int j) -> double& { return U[3 + i - j][j]; };
            for (int j = 0; j < n; ++j) {
                double d = at(j, j);
                for (int k = std::max(0, j - 3); k < j; ++k) d -= at(k, j) * at(k, j);
                if (d <= 0) throw std::runtime_error("Seems like the problem is ill-posed");
                d = std::sqrt(d);
                at(j, j) = d;
                for (int i = j + 1; i <= std::min(n - 1, j + 3); ++i) {
                    double s = at(j, i);
                    for (int k = std::max(0, i - 3); k < j; ++k) s -= at(k, j) * at(k, i);
                    at(j, i) = s / d;
                }
            }
            for (int i = 2; i < 5; ++i)
                for (int c = i - 1; c < n; ++c) U[4 - i][c] /= U[3][c - (i - 1)];
            Vec D(n);
            for (int c = 0; c < n; ++c) { D[c] = 1.0 / (U[3][c] * U[3][c]); U[3][c] = 1.0; }
            std::vector<Vec> B(4, Vec(n, 0.0));
            for (int i = n - 1; i >= 0; --i)
                for (int j = std::min(3, n - i - 1); j >= 0; --j) {
                    int rng = std::min(3, n - i - 1);
                    double s = 0.0;
                    if (j == 0) {
                        for (int k = 1; k <= rng; ++k) s -= U[3 - k][i + k] * B[3 - k][i + k];
                        s += D[i];
                        B[3][i] = s;
                    } else {
                        for (int k = 1; k <= rng; ++k) {
                            int diag = std::abs(k - j), ind = i + std::min(k, j);
                            s -= U[3 - k][i + k] * B[3 - diag][ind + diag];
                        }
                        B[3 - j][i + j] = s;
                    }
                }
            for (int c = 0; c < n; ++c) B[0][c] = 0.0;
            return B;
        };
        auto gcv = [&](double l) {
            std::vector<Vec> A(5, Vec(n));
            for (int r = 0; r < 5; ++r)
                for (int j = 0; j < n; ++j) A[r][j] = X[r][j] + l * wE[r][j];
            Vec c = solve_banded22(A, y);
            Vec res(n, 0.0);
            for (int i = 0; i < n; ++i)
                for (int j = std::max(0, i - n + 3); j < std::min(5, i + 3); ++j)
                    res[i] += wE[j][i + 2 - j] * c[i + 2 - j];
            double nr = 0;
            for (int i = 0; i < n; ++i) nr += (l * res[i]) * (l * res[i]);
            double numer = nr / n;
            std::vector<Vec> lhs(4, Vec(n));
            for (int r = 0; r < 4; ++r)
                for (int j = 0; j < n; ++j) lhs[r][j] = XtWX[r][j] + l * XtE[r][j];
            std::vector<Vec> Bb = b_inv(lhs);
            double tr = 0;
            for (int r = 0; r < 4; ++r)
                for (int j = 0; j < n; ++j) tr += Bb[r][j] * XtWX[r][j] * (r < 3 ? 2.0 : 1.0);
            double denom = (1 - tr / n) * (1 - tr / n);
            return numer / denom;
        };
        // scipy minimize_scalar(method='Bounded'), bounds (0, n), xatol 1e-5
        double xatol = 1e-5, sqrt_eps = std::sqrt(2.2e-16), gm = 0.5 * (3.0 - std::sqrt(5.0));
        double a = 0.0, b = n;
        double fulc = a + gm * (b - a), nfc = fulc, xf = fulc, rat = 0, e = 0, xx = xf;
        double fx = gcv(xx);
        int num = 1;
        double ffulc = fx, fnfc = fx, fu;
        double xm = 0.5 * (a + b), tol1 = sqrt_eps * std::fabs(xf) + xatol / 3.0, tol2 = 2 * tol1;
        while (std::fabs(xf - xm) > (tol2 - 0.5 * (b - a))) {
            bool golden = true;
            if (std::fabs(e) > tol1) {
                golden = false;
                double r = (xf - nfc) * (fx - ffulc);
                double q = (xf - fulc) * (fx - fnfc);
                double p = (xf - fulc) * q - (xf - nfc) * r;
                q = 2.0 * (q - r);
                if (q > 0.0) p = -p;
                q = std::fabs(q);
                r = e;
                e = rat;
                if (std::fabs(p) < std::fabs(0.5 * q * r) && p > q * (a - xf) && p < q * (b - xf)) {
                    rat = (p + 0.0) / q;
                    xx = xf + rat;
                    if ((xx - a) < tol2 || (b - xx) < tol2) {
                        double si = (xm - xf > 0) - (xm - xf < 0) + ((xm - xf) == 0);
                        rat = tol1 * si;
                    }
                } else golden = true;
            }
            if (golden) {
                e = xf >= xm ? a - xf : b - xf;
                rat = gm * e;
            }
            double si = (rat > 0) - (rat < 0) + (rat == 0);
            xx = xf + si * std::max(std::fabs(rat), tol1);
            fu = gcv(xx);
            ++num;
            if (fu <= fx) {
                if (xx >= xf) a = xf; else b = xf;
                fulc = nfc; ffulc = fnfc;
                nfc = xf; fnfc = fx;
                xf = xx; fx = fu;
            } else {
                if (xx < xf) a = xx; else b = xx;
                if (fu <= fnfc || nfc == xf) {
                    fulc = nfc; ffulc = fnfc;
                    nfc = xx; fnfc = fu;
                } else if (fu <= ffulc || fulc == xf || fulc == nfc) {
                    fulc = xx; ffulc = fu;
                }
            }
            xm = 0.5 * (a + b);
            tol1 = sqrt_eps * std::fabs(xf) + xatol / 3.0;
            tol2 = 2.0 * tol1;
            if (num >= 500) throw std::runtime_error("Unable to find minimum of the GCV function");
        }
        lam = xf;
    }
    std::vector<Vec> A(5, Vec(n));
    for (int r = 0; r < 5; ++r)
        for (int j = 0; j < n; ++j) A[r][j] = X[r][j] + lam * wE[r][j];
    Vec c = solve_banded22(A, y);
    BSpline s;
    s.k = 3;
    s.t = t;
    s.c.resize(nb);
    s.c[0] = c[0] * (t[5] + t[4] - 2 * t[3]) + c[1];
    s.c[1] = c[0] * (t[5] - t[3]) + c[1];
    for (int i = 1; i < n - 1; ++i) s.c[1 + i] = c[i];
    const int T = (int)t.size();
    s.c[nb - 2] = c[n - 1] * (t[T - 4] - t[T - 6]) + c[n - 2];
    s.c[nb - 1] = c[n - 1] * (2 * t[T - 4] - t[T - 5] - t[T - 6]) + c[n - 2];
    return s;
}

// ============================================================ extractor
SU2Solution::SU2Solution(const Gas& g, const std::vector<std::string>& sol, const SU2Mesh* m,
                         const std::vector<std::string>& species_order, const std::string& pl,
                         const std::string& average, double tol, bool quiet)
    : gas(g), mesh(m), plane(pl) {
    files = expand(sol);
    const int ns = g.ns, nv = g.nv;
    std::vector<std::string> names(ns);
    for (int s = 0; s < ns; ++s) names[s] = species_name(g, s);
    std::vector<std::string> order = species_order.empty() ? names : species_order;
    std::vector<int> col_of(ns);
    for (int s = 0; s < ns; ++s) {
        auto it = std::find(order.begin(), order.end(), names[s]);
        if (it == order.end()) throw std::runtime_error("species_order lacks " + names[s]);
        col_of[s] = (int)(it - order.begin());
    }
    struct Prim {
        Vec x, y, z, rho, T, Tv, E, Eve;
        std::vector<Vec> rs, vel;
        int ndim;
        bool has_z, has_cons;
    };
    std::vector<Prim> prims;
    for (auto& f : files) {
        Fields fl = read_solution(f);
        Prim p;
        p.has_z = fl.count("z") > 0;
        p.ndim = p.has_z ? 3 : 2;
        size_t np = fl.at("x").size();
        p.rs.resize(ns);
        p.rho.assign(np, 0.0);
        for (int s = 0; s < ns; ++s) {
            p.rs[s] = fl.at("Density_" + std::to_string(col_of[s]));
            for (auto& v : p.rs[s]) v = std::max(v, 0.0);
            for (size_t k = 0; k < np; ++k) p.rho[k] += p.rs[s][k];
        }
        const char* cc = "xyz";
        for (int d = 0; d < p.ndim; ++d) {
            std::string vn = std::string("Velocity_") + cc[d];
            if (fl.count(vn)) p.vel.push_back(fl.at(vn));
            else {
                Vec v = fl.at(std::string("Momentum_") + cc[d]);
                for (size_t k = 0; k < np; ++k) v[k] /= p.rho[k];
                p.vel.push_back(v);
            }
        }
        p.has_cons = fl.count("Energy") > 0;
        if (p.has_cons) { p.E = fl.at("Energy"); p.Eve = fl.at("Energy_ve"); }
        if (fl.count("Temperature_tr") && fl.count("Temperature_ve")) {
            p.T = fl.at("Temperature_tr");
            p.Tv = fl.at("Temperature_ve");
        } else {
            p.T.resize(np); p.Tv.resize(np);
            for (size_t k = 0; k < np; ++k) {
                double ke = 0;
                for (int d = 0; d < p.ndim; ++d) ke += p.vel[d][k] * p.vel[d][k];
                ke *= 0.5 * p.rho[k];
                double rr[NSM];
                for (int s = 0; s < ns; ++s) rr[s] = p.rs[s][k];
                temperatures(g, rr, p.E[k] - ke, p.Eve[k], p.T[k], p.Tv[k]);
            }
        }
        p.x = fl.at("x"); p.y = fl.at("y");
        if (p.has_z) p.z = fl.at("z");
        prims.push_back(std::move(p));
    }
    if (!quiet) printf("su2 %zu solution files with %zu points\n", prims.size(), prims[0].x.size());
    Prim d = prims[0];
    const size_t np = d.x.size();
    if (prims.size() > 1) {
        const double nf = (double)prims.size();
        for (int s = 0; s < ns; ++s)
            for (size_t k = 0; k < np; ++k) {
                double a = 0;
                for (auto& p : prims) a += p.rs[s][k];
                d.rs[s][k] = a / nf;
            }
        for (size_t k = 0; k < np; ++k) {
            double r = 0;
            for (int s = 0; s < ns; ++s) r += d.rs[s][k];
            d.rho[k] = r;
        }
        if (average == "conservative") {
            for (size_t k = 0; k < np; ++k) {
                double E = 0, Eve = 0, ke = 0;
                for (auto& p : prims) { E += p.E[k]; Eve += p.Eve[k]; }
                E /= nf; Eve /= nf;
                for (int c = 0; c < d.ndim; ++c) {
                    double mom = 0;
                    for (auto& p : prims) mom += p.rho[k] * p.vel[c][k];
                    d.vel[c][k] = mom / nf / d.rho[k];
                    ke += d.vel[c][k] * d.vel[c][k];
                }
                ke *= 0.5 * d.rho[k];
                double rr[NSM];
                for (int s = 0; s < ns; ++s) rr[s] = d.rs[s][k];
                temperatures(g, rr, E - ke, Eve, d.T[k], d.Tv[k]);
            }
        } else {
            for (size_t k = 0; k < np; ++k) {
                for (int c = 0; c < d.ndim; ++c) {
                    double a = 0;
                    for (auto& p : prims) a += p.vel[c][k];
                    d.vel[c][k] = a / nf;
                }
                double a = 0, b = 0;
                for (auto& p : prims) { a += p.T[k]; b += p.Tv[k]; }
                d.T[k] = a / nf; d.Tv[k] = b / nf;
            }
        }
    }
    // projection onto the plane
    Vec a = d.x, b(np), ua = d.vel[0], ub(np), uc(np, 0.0);
    if (!d.has_z) b = d.y, ub = d.vel[1];
    else if (plane == "axisym" || plane == "axisym3d") {
        for (size_t k = 0; k < np; ++k) {
            double r = std::sqrt(d.y[k] * d.y[k] + d.z[k] * d.z[k]), rs = r > 0 ? r : 1.0;
            b[k] = r;
            ub[k] = (d.vel[1][k] * d.y[k] + d.vel[2][k] * d.z[k]) / rs;
            uc[k] = (d.vel[2][k] * d.y[k] - d.vel[1][k] * d.z[k]) / rs;
        }
    } else {
        b = d.y; ub = d.vel[1]; uc = d.vel[2];
    }
    std::vector<Vec> F(nv);
    if (d.has_z) {
        auto ptp = [](const Vec& v) {
            return *std::max_element(v.begin(), v.end()) - *std::min_element(v.begin(), v.end());
        };
        double scale = std::max({ptp(a), ptp(b), 1e-30});
        std::vector<std::pair<int64_t, int64_t>> key(np);
        for (size_t k = 0; k < np; ++k)
            key[k] = {(int64_t)std::nearbyint(a[k] / (tol * scale)),
                      (int64_t)std::nearbyint(b[k] / (tol * scale))};
        std::vector<size_t> ord(np);
        std::iota(ord.begin(), ord.end(), 0);
        std::stable_sort(ord.begin(), ord.end(), [&](size_t i, size_t j) { return key[i] < key[j]; });
        inv.assign(np, 0);
        int nu = -1;
        for (size_t q = 0; q < np; ++q) {
            if (q == 0 || key[ord[q]] != key[ord[q - 1]]) ++nu;
            inv[ord[q]] = nu;
        }
        npts = nu + 1;
        Vec cnt(npts, 0.0);
        for (size_t k = 0; k < np; ++k) cnt[inv[k]] += 1.0;
        auto avg = [&](const Vec& v) {
            Vec o(npts, 0.0);
            for (size_t k = 0; k < np; ++k) o[inv[k]] += v[k];
            for (int k = 0; k < npts; ++k) o[k] /= cnt[k];
            return o;
        };
        pa = avg(a); pb = avg(b);
        for (int s = 0; s < ns; ++s) F[s] = avg(d.rs[s]);
        F[g.i_u] = avg(ua); F[g.i_v] = avg(ub); F[g.i_w] = avg(uc);
        F[g.i_T] = avg(d.T); F[g.i_Tv] = avg(d.Tv);
    } else {
        npts = (int)np;
        inv.resize(np);
        std::iota(inv.begin(), inv.end(), 0);
        pa = a; pb = b;
        for (int s = 0; s < ns; ++s) F[s] = d.rs[s];
        F[g.i_u] = ua; F[g.i_v] = ub; F[g.i_w] = uc;
        F[g.i_T] = d.T; F[g.i_Tv] = d.Tv;
    }
    fields.resize((size_t)nv * npts);
    for (int v = 0; v < nv; ++v) std::copy(F[v].begin(), F[v].end(), fields.begin() + (size_t)v * npts);
    tri.build(pa, pb);
}

void SU2Solution::sample(const Vec& px, const Vec& py, std::vector<double>& out) const {
    const int nv = gas.nv, n = (int)px.size();
    out.assign((size_t)nv * n, 0.0);
    int last = -1;
    for (int k = 0; k < n; ++k) {
        int t = tri.find(px[k], py[k], last);
        if (t >= 0) {
            last = t;
            const int* v = &tri.tv[3 * t];
            double x0 = pa[v[0]], y0 = pb[v[0]];
            double det = (pa[v[1]] - x0) * (pb[v[2]] - y0) - (pa[v[2]] - x0) * (pb[v[1]] - y0);
            double l1 = ((px[k] - x0) * (pb[v[2]] - y0) - (pa[v[2]] - x0) * (py[k] - y0)) / det;
            double l2 = ((pa[v[1]] - x0) * (py[k] - y0) - (px[k] - x0) * (pb[v[1]] - y0)) / det;
            double l0 = 1.0 - l1 - l2;
            for (int q = 0; q < nv; ++q) {
                const double* f = &fields[(size_t)q * npts];
                out[(size_t)q * n + k] = l0 * f[v[0]] + l1 * f[v[1]] + l2 * f[v[2]];
            }
        } else {
            int best = 0;
            double bd = INFINITY;
            for (int p = 0; p < npts; ++p) {
                double dd = (pa[p] - px[k]) * (pa[p] - px[k]) + (pb[p] - py[k]) * (pb[p] - py[k]);
                if (dd < bd) { bd = dd; best = p; }
            }
            for (int q = 0; q < nv; ++q) out[(size_t)q * n + k] = fields[(size_t)q * npts + best];
        }
    }
}

static std::vector<int> chain(const Vec& X, const Vec& Y) {
    const int n = (int)X.size();
    int start = (int)(std::min_element(X.begin(), X.end()) - X.begin());
    std::vector<char> used(n, 0);
    std::vector<int> order = {start};
    used[start] = 1;
    int cur = start;
    for (int it = 0; it < n - 1; ++it) {
        int best = -1;
        double bd = INFINITY;
        for (int j = 0; j < n; ++j) {
            if (used[j]) continue;
            double d = std::hypot(X[j] - X[cur], Y[j] - Y[cur]);
            if (d < bd) { bd = d; best = j; }
        }
        if (best < 0) break;
        order.push_back(best);
        used[best] = 1;
        cur = best;
    }
    return order;
}

WallCurve SU2Solution::wall_curve(const std::vector<std::string>& markers, double lam,
                                  int n_out) const {
    Vec X, Y;
    if (mesh && !markers.empty()) {
        std::vector<int> ids = mesh->marker_nodes(markers);
        std::vector<std::pair<double, double>> P;
        for (int id : ids) {
            int p = inv[id];
            P.push_back({std::nearbyint(pa[p] * 1e14) / 1e14, std::nearbyint(pb[p] * 1e14) / 1e14});
        }
        std::sort(P.begin(), P.end());
        P.erase(std::unique(P.begin(), P.end()), P.end());
        for (auto& q : P) { X.push_back(q.first); Y.push_back(q.second); }
    } else {
        const double* u = &fields[(size_t)gas.i_u * npts];
        const double* v = &fields[(size_t)gas.i_v * npts];
        const double* w = &fields[(size_t)gas.i_w * npts];
        double vmax = 0;
        for (int p = 0; p < npts; ++p) vmax = std::max(vmax, std::fabs(u[p]));
        for (int p = 0; p < npts; ++p)
            if (std::sqrt(u[p] * u[p] + v[p] * v[p] + w[p] * w[p]) < 1e-6 * vmax) {
                X.push_back(pa[p]);
                Y.push_back(pb[p]);
            }
        if (X.size() < 5)
            throw std::runtime_error("cannot locate the wall: give the .su2 mesh and the wall marker");
    }
    std::vector<int> ord = chain(X, Y);
    Vec px, py;
    for (size_t k = 0; k < ord.size(); ++k) {
        if (k > 0 && std::hypot(X[ord[k]] - px.back(), Y[ord[k]] - py.back()) <= 1e-14) continue;
        px.push_back(X[ord[k]]);
        py.push_back(Y[ord[k]]);
    }
    Vec s(px.size(), 0.0);
    for (size_t k = 1; k < px.size(); ++k) s[k] = s[k - 1] + std::hypot(px[k] - px[k - 1], py[k] - py[k - 1]);
    BSpline sx = smoothing_spline(s, px, lam), sy = smoothing_spline(s, py, lam);
    WallCurve wc;
    wc.s = linspace(s.front(), s.back(), n_out);
    const int m = n_out;
    wc.x.resize(m); wc.y.resize(m); wc.nx.resize(m); wc.ny.resize(m);
    wc.tx.resize(m); wc.ty.resize(m); wc.kappa.resize(m);
    Vec kap(m);
    for (int k = 0; k < m; ++k) {
        double S = wc.s[k];
        wc.x[k] = sx(S); wc.y[k] = sy(S);
        double dx = sx(S, 1), dy = sy(S, 1), ddx = sx(S, 2), ddy = sy(S, 2);
        double nr = std::hypot(dx, dy);
        wc.tx[k] = dx / nr; wc.ty[k] = dy / nr;
        wc.nx[k] = -wc.ty[k]; wc.ny[k] = wc.tx[k];
        kap[k] = (dx * ddy - dy * ddx) / (nr * nr * nr);
    }
    double h = 1e-3 * (s.back() - s.front());
    int inside = 0;
    for (int k = 0; k < m; ++k)
        inside += tri.find(wc.x[k] + h * wc.nx[k], wc.y[k] + h * wc.ny[k]) >= 0;
    double sigma = 1.0;
    if ((double)inside / m < 0.5) {
        sigma = -1.0;
        for (int k = 0; k < m; ++k) { wc.nx[k] = -wc.nx[k]; wc.ny[k] = -wc.ny[k]; }
    }
    for (int k = 0; k < m; ++k) wc.kappa[k] = -sigma * kap[k];
    return wc;
}

// =========================================================== base flow
BaseFlow su2_baseflow(const Gas& g, const std::vector<std::string>& solution,
                      const Vec& stations_in, const std::string& mesh_path,
                      const SU2Options& o) {
    std::unique_ptr<SU2Mesh> mesh;
    if (!mesh_path.empty()) mesh.reset(new SU2Mesh(mesh_path));
    SU2Solution ex(g, solution, mesh.get(), o.species_order, o.plane, o.average, 1e-9, o.quiet);
    WallCurve wc = ex.wall_curve(mesh ? o.wall_markers : std::vector<std::string>(),
                                 o.curve_smoothing);
    for (auto& v : wc.s) v += o.s0;
    Vec st = stations_in;
    if (o.station_axis == "x")
        for (auto& v : st) v = interp(v, wc.x, wc.s);
    double smax = *std::max_element(st.begin(), st.end()), smin = *std::min_element(st.begin(), st.end());
    if (smax > wc.s.back() || smin < wc.s.front()) {
        char buf[200];
        snprintf(buf, sizeof buf, "stations outside the wall curve [%.4g, %.4g] m", wc.s.front(), wc.s.back());
        throw std::runtime_error(buf);
    }
    struct W { double x, y, nx, ny, tx, ty, kappa; };
    auto wall_at = [&](double si) {
        return W{interp(si, wc.s, wc.x), interp(si, wc.s, wc.y), interp(si, wc.s, wc.nx),
                 interp(si, wc.s, wc.ny), interp(si, wc.s, wc.tx), interp(si, wc.s, wc.ty),
                 interp(si, wc.s, wc.kappa)};
    };
    const int nv = g.nv;
    auto profile = [&](double si, const Vec& yy, std::vector<double>& out) {
        W w = wall_at(si);
        Vec px(yy.size()), py(yy.size());
        for (size_t k = 0; k < yy.size(); ++k) { px[k] = w.x + yy[k] * w.nx; py[k] = w.y + yy[k] * w.ny; }
        std::vector<double> F;
        ex.sample(px, py, F);
        out = F;
        const size_t n = yy.size();
        for (size_t k = 0; k < n; ++k) {
            double u = F[(size_t)g.i_u * n + k], v = F[(size_t)g.i_v * n + k];
            out[(size_t)g.i_u * n + k] = u * w.tx + v * w.ty;
            out[(size_t)g.i_v * n + k] = u * w.nx + v * w.ny;
        }
    };
    double y_max = o.y_max, y_half = o.y_half;
    if (y_max <= 0 || y_half <= 0) {
        double span = 0.25 * (wc.s.back() - wc.s.front()) + 1e-9;
        Vec yp = linspace(0.0, span, o.probe_ny);
        Vec d99;
        std::vector<double> P;
        for (double si : st) {
            profile(si, yp, P);
            const double* u = &P[(size_t)g.i_u * o.probe_ny];
            int lim = std::max((int)(0.8 * o.probe_ny), 3);
            double ue = *std::max_element(u, u + lim);
            int k = 0;
            for (int j = 0; j < o.probe_ny; ++j)
                if (u[j] >= 0.99 * ue) { k = j; break; }
            d99.push_back(yp[std::max(k, 1)]);
        }
        if (y_max <= 0) y_max = o.y_max_factor * *std::max_element(d99.begin(), d99.end());
        if (y_half <= 0) {
            Vec sd = d99;
            std::sort(sd.begin(), sd.end());
            size_t m = sd.size();
            double med = m % 2 ? sd[m / 2] : 0.5 * (sd[m / 2 - 1] + sd[m / 2]);
            y_half = o.y_half_factor * med;
        }
    }
    BaseFlow bf;
    bf.gas = g;
    bf.x = st;
    bf.grid.build(o.ny, y_max, std::min(y_half, 0.45 * y_max));
    bf.nx = (int)st.size();
    bf.ny = o.ny;
    bf.nv = nv;
    bf.q.assign((size_t)bf.nx * nv * o.ny, 0.0);
    std::vector<double> P;
    for (int i = 0; i < bf.nx; ++i) {
        profile(st[i], bf.grid.y, P);
        for (int s = 0; s < g.ns; ++s)
            for (int j = 0; j < o.ny; ++j) P[(size_t)s * o.ny + j] = std::max(P[(size_t)s * o.ny + j], 0.0);
        std::copy(P.begin(), P.end(), bf.q.begin() + (size_t)i * nv * o.ny);
    }
    WallGeometry geo;
    geo.s = st;
    for (double si : st) {
        W w = wall_at(si);
        geo.xw.push_back(w.x); geo.yw.push_back(w.y); geo.nx.push_back(w.nx);
        geo.ny.push_back(w.ny); geo.kappa.push_back(w.kappa);
    }
    geo.axisymmetric = o.plane == "axisym" && o.axisymmetric;
    bf.geo = geo;
    bf.finish();
    if (o.smooth) bf.smooth(o.smooth);
    return bf;
}

}  // namespace pse
