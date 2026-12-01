// pse-nemo: LST, LPSE and NPSE for SU2-NEMO AIR-7 TTv boundary layers.
// Port of pse/driver.py, pse/config.py and pse/parallel.py.
//
// MPI (build with -DPSE_MPI): batches of modes are pulled from a lock-free
// RMA fetch-and-add counter on rank 0 (kept responsive by Iprobe pokes
// between stations), base-flow Jacobians live once per node in MPI-3 shared
// memory, results are gathered on rank 0.
#include "pse/io.hpp"
#include "pse/json.hpp"
#include "pse/kernels_api.hpp"
#include "pse/npse.hpp"
#include "pse/solver.hpp"
#include "pse/su2.hpp"
#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <map>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>
#ifdef PSE_MPI
#include <mpi.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace pse;

static const char* DEFAULTS = R"JSON({
  "case": {"name": "mach10_130kft_cone7", "mach": 10.0, "altitude_ft": 130000.0,
           "geometry": "cone", "half_angle_deg": 7.0},
  "gas": {"library": "su2tclib", "gas_model": null, "transport": "WILKE", "frozen": false,
          "species_order": null, "mpp_data_dir": null, "transport_fallback": "su2tclib",
          "gy_partner_bug": false},
  "baseflow": {"source": "similarity",
               "su2": {"mesh": null, "solution": null, "wall_markers": ["wall"],
                       "plane": "axisym", "average": "primitive", "curve_smoothing": null,
                       "s0": 0.0, "station_axis": "s"},
               "x_start": 0.6, "x_end": 1.8, "n_stations": 121, "ny": 161, "grid": "fd4",
               "y_max": null, "y_half": null, "y_max_factor": 4.0, "y_half_factor": 0.5,
               "wall_temperature": 1000.0, "adiabatic_wall": false,
               "freestream_Y": {"N2": 0.767, "O2": 0.233}, "smooth_passes": 1},
  "physics": {"viscous": true, "diffusion": true, "thermal_nonequilibrium": true,
              "species_floor": 1e-12, "trace_threshold": 1e-6},
  "wall_bc": {"thermal": "isothermal", "vibrational": "isothermal",
              "catalytic": "noncatalytic"},
  "analysis": {"type": "lpse"},
  "modes": {"f_min_hz": 80.0e3, "f_max_hz": 260.0e3, "n_frequencies": 96,
            "frequency_spacing": "linear", "beta_min": 0.0, "beta_max": 0.0, "n_beta": 1,
            "n_azimuthal": null, "c_guess": 0.92, "schedule": "center_out"},
  "pse": {"order": 2, "nonparallel": true, "far_field": "asymptotic", "alpha_tol": 1.0e-8,
          "alpha_iter": 20, "stabilize": 0.0, "mixed_derivatives": true,
          "min_step_factor": 1.0, "store_modes": false, "energy_norm": "kinetic",
          "i_start": 0, "mode_check": true},
  "npse": {"f0_hz": 165.0e3, "beta0": 0.0, "n_az0": null, "n_harmonics": 3, "n_spanwise": 0,
           "amplitudes": {"1,0": 1.0e-3}, "pad": 2, "nl_iter": 15, "nl_tol": 1.0e-6,
           "relax": 1.0, "mean_flow_distortion": true},
  "parallel": {"group_size": 1, "threads": 1, "backend": "cpu", "share_jacobians": true,
               "lockstep": true, "batch": 32, "native": true},
  "output": {"directory": "results", "file": "pse_modes.h5",
             "envelope_csv": "n_factor_envelope.csv", "save_baseflow": true}
})JSON";

// ================================================================ MPI
struct Par {
    int rank = 0, size = 1, local_rank = 0, node_rank = 0, node_size = 1;
#ifdef PSE_MPI
    MPI_Comm node = MPI_COMM_NULL;
    MPI_Win win = MPI_WIN_NULL, jwin = MPI_WIN_NULL;
    long long counter = 0;
#else
    long long counter = 0;
#endif
    void init(int* argc, char*** argv) {
#ifdef PSE_MPI
        int prov;
        MPI_Init_thread(argc, argv, MPI_THREAD_FUNNELED, &prov);
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        MPI_Comm_size(MPI_COMM_WORLD, &size);
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node);
        MPI_Comm_rank(node, &node_rank);
        MPI_Comm_size(node, &node_size);
        local_rank = node_rank;
#else
        (void)argc; (void)argv;
#endif
    }
    void finalize() {
#ifdef PSE_MPI
        if (jwin != MPI_WIN_NULL) MPI_Win_free(&jwin);
        MPI_Comm_free(&node);
        MPI_Finalize();
#endif
    }
    void log(const char* fmt, ...) const __attribute__((format(printf, 2, 3))) {
        if (rank) return;
        va_list ap;
        va_start(ap, fmt);
        vprintf(fmt, ap);
        va_end(ap);
        printf("\n");
        fflush(stdout);
    }
    // node-shared array (plain allocation when serial)
    double* shared(size_t n, std::vector<double>& own) {
#ifdef PSE_MPI
        if (size > 1 && node_size > 1) {
            double* base;
            MPI_Aint bytes = node_rank == 0 ? (MPI_Aint)(n * sizeof(double)) : 0;
            MPI_Win_allocate_shared(bytes, sizeof(double), MPI_INFO_NULL, node, &base, &jwin);
            MPI_Aint sz;
            int du;
            MPI_Win_shared_query(jwin, 0, &sz, &du, &base);
            return base;
        }
#endif
        own.assign(n, 0.0);
        return own.data();
    }
    void node_barrier() {
#ifdef PSE_MPI
        if (jwin != MPI_WIN_NULL) MPI_Win_fence(0, jwin);
#endif
    }
    void open_counter() {
        counter = 0;
#ifdef PSE_MPI
        if (size > 1)
            MPI_Win_create(rank == 0 ? &counter : nullptr, rank == 0 ? sizeof(long long) : 0,
                           sizeof(long long), MPI_INFO_NULL, MPI_COMM_WORLD, &win);
#endif
    }
    long long next() {
#ifdef PSE_MPI
        if (win != MPI_WIN_NULL) {
            long long one = 1, out = 0;
            MPI_Win_lock(MPI_LOCK_EXCLUSIVE, 0, 0, win);
            MPI_Fetch_and_op(&one, &out, MPI_LONG_LONG, 0, 0, MPI_SUM, win);
            MPI_Win_unlock(0, win);
            return out;
        }
#endif
        return counter++;
    }
    void close_counter() {
#ifdef PSE_MPI
        if (win != MPI_WIN_NULL) {
            MPI_Barrier(MPI_COMM_WORLD);
            MPI_Win_free(&win);
        }
#endif
    }
};

#ifdef PSE_MPI
static void mpi_poke() {
    int flag;
    MPI_Iprobe(MPI_ANY_SOURCE, MPI_ANY_TAG, MPI_COMM_WORLD, &flag, MPI_STATUS_IGNORE);
}
#endif

// ----------------------------------------------- record serialisation
struct Buf {
    std::string b;
    void put(const void* p, size_t n) { b.append((const char*)p, n); }
    template <class T> void v(const T& x) { put(&x, sizeof x); }
    template <class T> void vec(const std::vector<T>& x) {
        size_t n = x.size();
        v(n);
        put(x.data(), n * sizeof(T));
    }
    void str(const std::string& s) { size_t n = s.size(); v(n); put(s.data(), n); }
};
struct Rd {
    const char* p;
    template <class T> void v(T& x) { memcpy(&x, p, sizeof x); p += sizeof x; }
    template <class T> void vec(std::vector<T>& x) {
        size_t n;
        v(n);
        x.resize(n);
        memcpy(x.data(), p, n * sizeof(T));
        p += n * sizeof(T);
    }
    void str(std::string& s) { size_t n; v(n); s.assign(p, n); p += n; }
};
static void pack(Buf& b, const ModeRecord& r) {
    b.v(r.index); b.v(r.seconds);
    const PSEResult& x = r.r;
    b.v(x.mode.f_hz); b.v(x.mode.beta); b.v(x.mode.n_az); b.v(x.ok);
    b.str(x.message);
    b.vec(x.x); b.vec(x.sigma); b.vec(x.N); b.vec(x.N_alpha); b.vec(x.amplitude);
    b.vec(x.c_phase); b.vec(x.far_fraction); b.vec(x.p_wall); b.vec(x.alpha);
    size_t nm = x.modes.size();
    b.v(nm);
    for (auto& m : x.modes) b.vec(m);
}
static ModeRecord unpack(Rd& r) {
    ModeRecord m;
    r.v(m.index); r.v(m.seconds);
    PSEResult& x = m.r;
    r.v(x.mode.f_hz); r.v(x.mode.beta); r.v(x.mode.n_az); r.v(x.ok);
    r.str(x.message);
    r.vec(x.x); r.vec(x.sigma); r.vec(x.N); r.vec(x.N_alpha); r.vec(x.amplitude);
    r.vec(x.c_phase); r.vec(x.far_fraction); r.vec(x.p_wall); r.vec(x.alpha);
    size_t nm;
    r.v(nm);
    x.modes.resize(nm);
    for (auto& v : x.modes) r.vec(v);
    return m;
}

static std::vector<ModeRecord> gather(Par& par, const std::vector<ModeRecord>& local) {
#ifdef PSE_MPI
    if (par.size > 1) {
        Buf b;
        size_t n = local.size();
        b.v(n);
        for (auto& r : local) pack(b, r);
        long long len = (long long)b.b.size();
        std::vector<long long> lens(par.size);
        MPI_Gather(&len, 1, MPI_LONG_LONG, lens.data(), 1, MPI_LONG_LONG, 0, MPI_COMM_WORLD);
        std::vector<int> cnt(par.size), disp(par.size);
        std::string all;
        if (par.rank == 0) {
            long long t = 0;
            for (int k = 0; k < par.size; ++k) { cnt[k] = (int)lens[k]; disp[k] = (int)t; t += lens[k]; }
            all.resize(t);
        }
        MPI_Gatherv(b.b.data(), (int)len, MPI_BYTE, &all[0], cnt.data(), disp.data(), MPI_BYTE, 0,
                    MPI_COMM_WORLD);
        std::vector<ModeRecord> out;
        if (par.rank == 0)
            for (int k = 0; k < par.size; ++k) {
                Rd r{all.data() + disp[k]};
                size_t m;
                r.v(m);
                for (size_t q = 0; q < m; ++q) out.push_back(unpack(r));
            }
        std::stable_sort(out.begin(), out.end(),
                         [](const ModeRecord& a, const ModeRecord& b) { return a.index < b.index; });
        return out;
    }
#endif
    (void)par;
    return local;
}

// ============================================================= config
static Json load_config(const char* path, const Json& over) {
    Json cfg = Json::parse(DEFAULTS);
    if (path) {
        std::ifstream f(path);
        if (!f) throw std::runtime_error(std::string("cannot open ") + path);
        std::stringstream ss;
        ss << f.rdbuf();
        cfg = merge(cfg, Json::parse(ss.str()));
    }
    return merge(cfg, over);
}

static std::vector<Mode> mode_list(const Json& cfg) {
    const Json& m = cfg["modes"];
    int n = m["n_frequencies"].integer();
    double lo = m["f_min_hz"].num(), hi = m["f_max_hz"].num();
    std::vector<double> f(n);
    if (m["frequency_spacing"].str() == "log") {
        Vec e = linspace(std::log10(lo), std::log10(hi), n);
        for (int k = 0; k < n; ++k) f[k] = std::pow(10.0, e[k]);
        if (n > 0) { f[0] = lo; f[n - 1] = hi; }
    } else f = linspace(lo, hi, n);
    std::vector<std::pair<double, int>> span;
    if (!m["n_azimuthal"].is_null() && !m["n_azimuthal"].a.empty()) {
        for (auto& k : m["n_azimuthal"].a) span.push_back({0.0, k.integer()});
    } else {
        int nb = std::max(1, m["n_beta"].integer());
        if (nb == 1) span.push_back({m["beta_min"].num(), -1});
        else
            for (double b : linspace(m["beta_min"].num(), m["beta_max"].num(), nb)) span.push_back({b, -1});
    }
    std::vector<Mode> out;
    for (double fi : f)
        for (auto& s : span) {
            Mode md;
            md.f_hz = fi;
            md.beta = s.first;
            md.n_az = s.second;
            out.push_back(md);
        }
    return out;
}

static std::vector<int> schedule_order(const std::vector<Mode>& modes, const std::string& how) {
    int n = (int)modes.size();
    std::vector<int> o(n);
    std::iota(o.begin(), o.end(), 0);
    if (how == "sequential" || n < 3) return o;
    double fmin = INFINITY, fmax = -INFINITY;
    for (auto& m : modes) { fmin = std::min(fmin, m.f_hz); fmax = std::max(fmax, m.f_hz); }
    double fc = 0.5 * (fmin + fmax);
    std::stable_sort(o.begin(), o.end(), [&](int a, int b) {
        return std::fabs(modes[a].f_hz - fc) < std::fabs(modes[b].f_hz - fc);
    });
    return o;
}

static std::map<MN, double> parse_amplitudes(const Json& d) {
    std::map<MN, double> out;
    for (auto& kv : d.o) {
        std::string k;
        for (char c : kv.first)
            if (c != '(' && c != ')') k += c;
        int m, n;
        if (sscanf(k.c_str(), "%d,%d", &m, &n) != 2) throw std::runtime_error("bad amplitude key " + kv.first);
        out[{m, n}] = kv.second.num();
    }
    return out;
}

static std::string upper(std::string s) {
    for (auto& c : s) c = (char)toupper(c);
    return s;
}

static Gas build_gas(const Json& cfg, std::string& libname, std::string& model,
                     std::string& trname) {
    const Json& g = cfg["gas"];
    std::string lib = g["library"].is_null() ? "su2tclib" : g["library"].str();
    for (auto& c : lib) c = (char)tolower(c);
    int L;
    if (lib == "su2tclib" || lib == "su2_noneq" || lib == "su2") {
        std::string gm = g["gas_model"].is_null() ? "AIR-7" : upper(g["gas_model"].str());
        if (gm != "AIR-7") throw std::runtime_error("only GAS_MODEL= AIR-7 is implemented");
        L = LIB_SU2; libname = "su2tclib"; model = "AIR-7";
    } else if (lib == "mutationpp" || lib == "mpp" || lib == "mutation++") {
        L = LIB_MPP; libname = "mutationpp";
        model = g["gas_model"].is_null() ? "air_7" : g["gas_model"].str();
    } else throw std::runtime_error("unknown thermochemical library '" + lib + "'");
    trname = upper(g["transport"].str());
    int tr = TR_WILKE;
    if (trname == "WILKE") tr = TR_WILKE;
    else if (trname == "GUPTA-YOS") tr = TR_GUPTAYOS;
    else if (trname == "SUTHERLAND") tr = TR_SUTHERLAND;
    else if (trname == "CHAPMANN-ENSKOG") tr = TR_CE;
    else throw std::runtime_error("unknown transport model " + trname);
    return make_gas(L, tr, g["frozen"].boolean(), g["gy_partner_bug"].boolean());
}

static std::vector<std::string> strlist(const Json& j) {
    std::vector<std::string> o;
    if (j.t == Json::STR) o.push_back(j.s);
    else for (auto& e : j.a) o.push_back(e.str());
    return o;
}

static BaseFlow build_baseflow(const Json& cfg, const Gas& gas, bool verbose) {
    const Json& b = cfg["baseflow"];
    Vec x = linspace(b["x_start"].num(), b["x_end"].num(), b["n_stations"].integer());
    if (b["grid"].str() != "fd4") throw std::runtime_error("the batched kernels need grid fd4");
    if (b["source"].str() == "su2") {
        const Json& s = b["su2"];
        if (s["solution"].is_null()) throw std::runtime_error("baseflow.su2.solution is not set");
        SU2Options o;
        o.wall_markers = strlist(s["wall_markers"]);
        o.ny = b["ny"].integer();
        o.y_max = b["y_max"].is_null() ? -1 : b["y_max"].num();
        o.y_half = b["y_half"].is_null() ? -1 : b["y_half"].num();
        o.y_max_factor = b["y_max_factor"].num();
        o.y_half_factor = b["y_half_factor"].num();
        o.plane = s["plane"].str();
        if (!cfg["gas"]["species_order"].is_null()) o.species_order = strlist(cfg["gas"]["species_order"]);
        o.average = s["average"].str();
        o.smooth = b["smooth_passes"].integer();
        o.curve_smoothing = s["curve_smoothing"].is_null() ? -1 : s["curve_smoothing"].num();
        o.quiet = !verbose;
        o.s0 = s["s0"].num();
        o.station_axis = s["station_axis"].str();
        return su2_baseflow(gas, strlist(s["solution"]), x,
                            s["mesh"].is_null() ? "" : s["mesh"].str(), o);
    }
    const Json& c = cfg["case"];
    double M = c["mach"].num();
    Freestream fs = us1976_freestream(M, c["altitude_ft"].num());
    double ang = c["half_angle_deg"].num() * PI / 180.0;
    EdgeState e{M, fs.T, fs.p};
    std::string geo = c["geometry"].str();
    if (geo == "cone") e = cone_edge(M, ang, fs.T, fs.p);
    else if (geo == "wedge") e = wedge_edge(M, ang, fs.T, fs.p);
    Vec Y(gas.ns, 0.0);
    for (auto& kv : b["freestream_Y"].o) {
        int s = species_index(gas, kv.first.c_str());
        if (s < 0) throw std::runtime_error("unknown species " + kv.first);
        Y[s] = kv.second.num();
    }
    SimilarityOptions o;
    o.Tw = b["wall_temperature"].num();
    o.adiabatic = b["adiabatic_wall"].boolean();
    o.cone = geo == "cone";
    o.theta_c = ang;
    o.ny = b["ny"].integer();
    o.y_max = b["y_max"].is_null() ? -1 : b["y_max"].num();
    o.y_half = b["y_half"].is_null() ? -1 : b["y_half"].num();
    return similarity_baseflow(gas, x, e.M_e, e.T_e, e.p_e, Y, o);
}

static PSEOptions pse_options(const Json& cfg) {
    const Json& o = cfg["pse"];
    const Json& p = cfg["physics"];
    PSEOptions r;
    r.alpha_tol = o["alpha_tol"].num();
    r.alpha_iter = o["alpha_iter"].integer();
    r.order = o["order"].integer();
    r.nonparallel = o["nonparallel"].boolean();
    r.far = o["far_field"].str();
    r.stabilize = o["stabilize"].num();
    r.mixed = o["mixed_derivatives"].boolean();
    r.min_step_factor = o["min_step_factor"].num();
    r.store_modes = o["store_modes"].boolean();
    r.energy_norm = o["energy_norm"].str();
    r.species_floor = p["species_floor"].num();
    r.trace_threshold = p["trace_threshold"].num();
    return r;
}

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void mkdirs(const std::string& d) {
    std::string cur;
    std::stringstream ss(d);
    std::string part;
    if (!d.empty() && d[0] == '/') cur = "/";
    while (std::getline(ss, part, '/')) {
        if (part.empty()) continue;
        cur += part + "/";
        mkdir(cur.c_str(), 0755);
    }
}

static void save_bf(const Json& cfg, const BaseFlow& bf, const Par& par) {
    const Json& out = cfg["output"];
    if (par.rank == 0 && out["save_baseflow"].boolean())
        save_baseflow(out["directory"].str() + "/baseflow.npz", bf);
}

static int run(const Json& cfg_in, Par& par) {
    Json cfg = cfg_in;
    const Json& pc = cfg["parallel"];
#ifdef _OPENMP
    if (!getenv("OMP_NUM_THREADS")) omp_set_num_threads(std::max(1, pc["threads"].integer()));
#endif
    double t0 = now();
    if (pc["group_size"].integer() > 1)
        par.log("pse group_size %d ignored: the batched kernels march whole modes per rank",
                pc["group_size"].integer());
    std::string bname = pse_backend() == 1 ? "cuda" : "cpu";
    par.log("pse backend %s on %d ranks, %d per node", bname.c_str(), par.size, par.node_size);
    std::string lib, gmodel, trn;
    Gas gas = build_gas(cfg, lib, gmodel, trn);
    BaseFlow bf = build_baseflow(cfg, gas, par.rank == 0);
    std::string kind = cfg["analysis"]["type"].str();
    for (auto& c : kind) c = (char)tolower(c);
    std::string names;
    for (int s = 0; s < gas.ns; ++s) names += std::string(s ? " " : "") + species_name(gas, s);
    par.log("pse gas %s %s transport %s species %s", lib.c_str(), gmodel.c_str(), trn.c_str(),
            names.c_str());
    par.log("pse base flow %d stations by %d wall normal points, delta99 at the last station "
            "%.4e m, Re_x %.3e", bf.nx, bf.ny, bf.edge["delta99"].back(), bf.edge["Re_x"].back());
    const Json& out = cfg["output"];
    std::string odir = out["directory"].str();
    if (par.rank == 0) mkdirs(odir);
    const Json& ph = cfg["physics"];
    Model md{ph["viscous"].boolean() ? 1 : 0, ph["diffusion"].boolean() ? 1 : 0,
             ph["thermal_nonequilibrium"].boolean() ? 1 : 0};
    const Json& w = cfg["wall_bc"];
    WallBC wb;
    wb.thermal = w["thermal"].str();
    wb.vibrational = w["vibrational"].str();
    wb.catalytic = w["catalytic"].str();
    PSEOptions po = pse_options(cfg);
    int nbatch = std::max(1, pc["batch"].integer());
    int i0 = cfg["pse"]["i_start"].integer();
    double cg = cfg["modes"]["c_guess"].num();

    if (kind == "npse") {
        if (par.rank == 0) {
            const Json& n = cfg["npse"];
            Solver s(bf, md, wb, po, std::max(nbatch, 8), par.local_rank);
            s.build_store();
            NPSEOptions no;
            no.M = n["n_harmonics"].integer();
            no.N = n["n_spanwise"].integer();
            no.pad = n["pad"].integer();
            no.nl_iter = n["nl_iter"].integer();
            no.nl_tol = n["nl_tol"].num();
            no.relax = n["relax"].num();
            no.mfd = n["mean_flow_distortion"].boolean();
            NPSESolver ns(s, no);
            NPSEResult r = ns.march(n["f0_hz"].num(), n["beta0"].num(),
                                    n["n_az0"].is_null() ? -1 : n["n_az0"].integer(),
                                    parse_amplitudes(n["amplitudes"]), i0, -1, cg);
            Json meta = Json::object();
            meta["config"] = cfg;
            std::string path = odir + "/npse.npz";
            save_npse(path, r, meta.dump());
            par.log("pse npse done in %.1f s, results in %s", now() - t0, path.c_str());
        }
        save_bf(cfg, bf, par);
        return 0;
    }

    Solver solver(bf, md, wb, po, nbatch, par.local_rank);
    {
        double tj = now();
        std::vector<double> own;
        double* J = par.shared(solver.store_size(), own);
        par.node_barrier();
        compute_jacobian_store(bf, md, po.species_floor, J, par.node_rank, par.node_size);
        par.node_barrier();
        if (!own.empty()) solver.Jown.swap(own), J = solver.Jown.data();
        solver.use_store(J);
        par.log("pse base flow Jacobians shared in %.1f s", now() - tj);
    }
    std::vector<Mode> modes = mode_list(cfg);
    std::vector<int> order = schedule_order(modes, cfg["modes"]["schedule"].str());
    par.log("pse %s sweep of %d modes over %d ranks in %d groups of %d", kind.c_str(),
            (int)modes.size(), par.size, par.size, 1);
    bool check = cfg["pse"]["mode_check"].boolean();
    int chunk = kind == "lst" ? 1 : nbatch;
    std::vector<std::vector<int>> chunks;
    for (size_t k = 0; k < order.size(); k += chunk)
        chunks.push_back(std::vector<int>(order.begin() + k,
                                          order.begin() + std::min(order.size(), k + chunk)));
    if (kind == "lpse") par.log("pse lockstep batches of %d modes, %d batches", chunk, (int)chunks.size());
    std::vector<ModeRecord> local;
    par.open_counter();
#ifdef PSE_MPI
    if (par.size > 1) progress_hook = mpi_poke;
#endif
    while (true) {
        long long kb = par.next();
        if (kb >= (long long)chunks.size()) break;
        const std::vector<int>& ids = chunks[kb];
        std::vector<Mode> sub;
        for (int k : ids) sub.push_back(modes[k]);
        double t1 = now();
        std::vector<PSEResult> rs;
        try {
            if (kind == "lst") rs.push_back(solver.lst_track(sub[0], i0, -1, cg));
            else rs = solver.march(sub, i0, -1, cg, check);
        } catch (std::exception& e) {
            rs.clear();
            for (auto& m : sub) {
                PSEResult r;
                r.mode = m;
                r.ok = false;
                r.message = std::string("exception ") + e.what();
                rs.push_back(r);
            }
        }
        double dt = (now() - t1) / rs.size();
        for (size_t q = 0; q < rs.size(); ++q) {
            ModeRecord rec;
            rec.index = ids[q];
            rec.seconds = dt;
            rec.r = std::move(rs[q]);
            local.push_back(std::move(rec));
            if (par.rank == 0 && kind == "lst")
                printf("pse mode %lld of %zu f %.1f kHz %.1f s\n", kb + 1, modes.size(),
                       modes[ids[q]].f_hz / 1e3, dt), fflush(stdout);
        }
    }
    progress_hook = nullptr;
    par.close_counter();
    std::vector<ModeRecord> merged = gather(par, local);
    if (par.rank == 0) {
        std::stable_sort(merged.begin(), merged.end(),
                         [](const ModeRecord& a, const ModeRecord& b) { return a.index < b.index; });
        Json meta = Json::object();
        meta["config"] = cfg;
        meta["wall_time"] = now() - t0;
        meta["ranks"] = par.size;
        meta["n_modes"] = (int)modes.size();
        Json sp = Json::array();
        for (int s = 0; s < gas.ns; ++s) sp.push(Json(species_name(gas, s)));
        meta["species"] = sp;
        meta["analysis"] = kind;
        std::string path = save_modes(odir + "/" + out["file"].str(), merged, meta.dump());
        std::vector<double> xg, env, fb;
        if (envelope(merged, xg, env, fb)) {
            write_envelope_csv(odir + "/" + out["envelope_csv"].str(), xg, env, fb,
                               {{"case", cfg["case"]["name"].str()}, {"analysis", kind}});
            int k = (int)(std::max_element(env.begin(), env.end()) - env.begin());
            par.log("pse N max %.3f at x %.4f m for f %.1f kHz", env[k], xg[k],
                    (std::isnan(fb[k]) ? 0.0 : fb[k]) / 1e3);
        }
        par.log("pse results in %s", path.c_str());
        par.log("pse done in %.1f s, results in %s", now() - t0, odir.c_str());
    }
    save_bf(cfg, bf, par);
    return 0;
}

static void usage() {
    printf("usage pse-nemo config.json with options\n"
           "  -o DIR             output directory\n"
           "  --su2-solution F   SU2 restart file or glob\n"
           "  --su2-mesh F       SU2 mesh file\n"
           "  --analysis K       lst or lpse or npse\n"
           "  --library L        su2tclib or mutationpp\n"
           "  --nf N             number of frequencies\n"
           "  --batch B          modes per batch\n"
           "  --dump-config F    write the resolved config and exit\n");
}

int main(int argc, char** argv) {
    Par par;
    par.init(&argc, &argv);
    int rc = 0;
    try {
        const char* cfgpath = nullptr;
        std::string dump;
        Json over = Json::object();
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto val = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
                return argv[++i];
            };
            if (a == "-h" || a == "--help") { if (par.rank == 0) usage(); par.finalize(); return 0; }
            else if (a == "-o" || a == "--output") over["output"]["directory"] = val();
            else if (a == "--su2-solution") {
                over["baseflow"]["source"] = "su2";
                over["baseflow"]["su2"]["solution"] = val();
            } else if (a == "--su2-mesh") {
                over["baseflow"]["source"] = "su2";
                over["baseflow"]["su2"]["mesh"] = val();
            } else if (a == "--analysis") over["analysis"]["type"] = val();
            else if (a == "--library") over["gas"]["library"] = val();
            else if (a == "--nf") over["modes"]["n_frequencies"] = std::stoi(val());
            else if (a == "--batch") over["parallel"]["batch"] = std::stoi(val());
            else if (a == "--group-size") over["parallel"]["group_size"] = std::stoi(val());
            else if (a == "--dump-config") dump = val();
            else if (!a.empty() && a[0] == '-') throw std::runtime_error("unknown option " + a);
            else cfgpath = argv[i];
        }
        Json cfg = load_config(cfgpath, over);
        if (!dump.empty()) {
            if (par.rank == 0) {
                std::ofstream f(dump);
                f << cfg.dump(2) << "\n";
            }
        } else rc = run(cfg, par);
    } catch (std::exception& e) {
        fprintf(stderr, "pse error %s\n", e.what());
        rc = 1;
#ifdef PSE_MPI
        MPI_Abort(MPI_COMM_WORLD, 1);
#endif
    }
    par.finalize();
    return rc;
}
