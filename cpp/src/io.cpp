// .npz writer (stored zip of .npy members) and result files.
#include "pse/io.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <numeric>
#include <stdexcept>

namespace pse {

static uint32_t crc32(const std::string& d) {
    static uint32_t tab[256];
    static bool init = false;
    if (!init) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            tab[i] = c;
        }
        init = true;
    }
    uint32_t c = 0xFFFFFFFFu;
    for (unsigned char ch : d) c = tab[(c ^ ch) & 0xFF] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

void Npz::add_raw(const std::string& k, const std::string& descr, const std::vector<size_t>& shape,
                  const void* data, size_t nbytes) {
    std::string sh = "(";
    for (size_t i = 0; i < shape.size(); ++i) sh += std::to_string(shape[i]) + (shape.size() == 1 ? "," : (i + 1 < shape.size() ? ", " : ""));
    sh += ")";
    std::string hdr = "{'descr': '" + descr + "', 'fortran_order': False, 'shape': " + sh + ", }";
    size_t tot = 10 + hdr.size() + 1;
    hdr += std::string((64 - tot % 64) % 64, ' ') + "\n";
    std::string f = "\x93NUMPY";
    f += (char)1;
    f += (char)0;
    uint16_t hl = (uint16_t)hdr.size();
    f += (char)(hl & 0xFF);
    f += (char)(hl >> 8);
    f += hdr;
    f.append((const char*)data, nbytes);
    files.push_back({k + ".npy", f});
}

void Npz::add_f8(const std::string& k, const std::vector<double>& v, std::vector<size_t> shape) {
    if (shape.empty()) shape = {v.size()};
    add_raw(k, "<f8", shape, v.data(), v.size() * 8);
}
void Npz::add_c16(const std::string& k, const std::vector<std::complex<double>>& v, std::vector<size_t> shape) {
    if (shape.empty()) shape = {v.size()};
    add_raw(k, "<c16", shape, v.data(), v.size() * 16);
}
void Npz::add_i8(const std::string& k, const std::vector<long long>& v, std::vector<size_t> shape) {
    if (shape.empty()) shape = {v.size()};
    add_raw(k, "<i8", shape, v.data(), v.size() * 8);
}
void Npz::add_scalar(const std::string& k, double v) { add_raw(k, "<f8", {}, &v, 8); }
void Npz::add_int(const std::string& k, long long v) { add_raw(k, "<i8", {}, &v, 8); }
void Npz::add_bool(const std::string& k, bool v) {
    char c = v ? 1 : 0;
    add_raw(k, "|b1", {}, &c, 1);
}
static std::u32string utf32(const std::string& s) {
    std::u32string o;
    for (size_t i = 0; i < s.size();) {
        unsigned char c = s[i];
        char32_t cp;
        int n;
        if (c < 0x80) { cp = c; n = 1; }
        else if ((c >> 5) == 6) { cp = c & 31; n = 2; }
        else if ((c >> 4) == 14) { cp = c & 15; n = 3; }
        else { cp = c & 7; n = 4; }
        for (int k = 1; k < n && i + k < s.size(); ++k) cp = (cp << 6) | (s[i + k] & 63);
        o += cp;
        i += n;
    }
    return o;
}
void Npz::add_str(const std::string& k, const std::string& v) {
    std::u32string u = utf32(v);
    size_t L = std::max<size_t>(1, u.size());
    u.resize(L, 0);
    add_raw(k, "<U" + std::to_string(L), {}, u.data(), L * 4);
}
void Npz::add_strs(const std::string& k, const std::vector<std::string>& v) {
    size_t L = 1;
    std::vector<std::u32string> u;
    for (auto& s : v) { u.push_back(utf32(s)); L = std::max(L, u.back().size()); }
    std::u32string all;
    for (auto& s : u) { std::u32string t = s; t.resize(L, 0); all += t; }
    add_raw(k, "<U" + std::to_string(L), {v.size()}, all.data(), all.size() * 4);
}

void Npz::write(const std::string& path) const {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    auto w16 = [&](uint16_t v) { fwrite(&v, 2, 1, f); };
    auto w32 = [&](uint32_t v) { fwrite(&v, 4, 1, f); };
    std::vector<uint32_t> off;
    std::vector<uint32_t> crc;
    uint32_t pos = 0;
    for (auto& fl : files) {
        uint32_t c = crc32(fl.second);
        crc.push_back(c);
        off.push_back(pos);
        w32(0x04034b50); w16(20); w16(0); w16(0); w16(0); w16(0x21);
        w32(c); w32((uint32_t)fl.second.size()); w32((uint32_t)fl.second.size());
        w16((uint16_t)fl.first.size()); w16(0);
        fwrite(fl.first.data(), 1, fl.first.size(), f);
        fwrite(fl.second.data(), 1, fl.second.size(), f);
        pos += 30 + (uint32_t)fl.first.size() + (uint32_t)fl.second.size();
    }
    uint32_t cd0 = pos, cds = 0;
    for (size_t k = 0; k < files.size(); ++k) {
        auto& fl = files[k];
        w32(0x02014b50); w16(20); w16(20); w16(0); w16(0); w16(0); w16(0x21);
        w32(crc[k]); w32((uint32_t)fl.second.size()); w32((uint32_t)fl.second.size());
        w16((uint16_t)fl.first.size()); w16(0); w16(0); w16(0); w16(0); w32(0); w32(off[k]);
        fwrite(fl.first.data(), 1, fl.first.size(), f);
        cds += 46 + (uint32_t)fl.first.size();
    }
    w32(0x06054b50); w16(0); w16(0); w16((uint16_t)files.size()); w16((uint16_t)files.size());
    w32(cds); w32(cd0); w16(0);
    fclose(f);
}

// ------------------------------------------------------------ results
std::string save_modes(const std::string& path_in, const std::vector<ModeRecord>& recs,
                       const std::string& meta) {
    std::string path = path_in;
    auto ends = [&](const std::string& s) {
        return path.size() >= s.size() && path.compare(path.size() - s.size(), s.size(), s) == 0;
    };
    if (ends(".h5")) path = path.substr(0, path.size() - 3) + ".npz";
    else if (ends(".hdf5")) path = path.substr(0, path.size() - 5) + ".npz";
    else if (!ends(".npz")) path += ".npz";
    Npz z;
    z.add_str("meta", meta);
    for (auto& rc : recs) {
        char pre[32];
        snprintf(pre, sizeof pre, "mode_%05d/", rc.index);
        const PSEResult& r = rc.r;
        std::string p = pre;
        z.add_f8(p + "x", r.x);
        if (r.alpha.empty()) z.add_f8(p + "alpha", {});
        else z.add_c16(p + "alpha", r.alpha);
        z.add_f8(p + "sigma", r.sigma);
        z.add_f8(p + "N", r.N);
        z.add_f8(p + "N_alpha", r.N_alpha);
        z.add_f8(p + "amplitude", r.amplitude);
        z.add_f8(p + "c_phase", r.c_phase);
        z.add_scalar(p + "f_hz", r.mode.f_hz);
        z.add_scalar(p + "beta", r.mode.beta);
        z.add_bool(p + "ok", r.ok);
        z.add_str(p + "message", r.message);
        z.add_int(p + "n_az", r.mode.n_az);
        if (!r.modes.empty()) {
            std::vector<std::complex<double>> all;
            for (auto& m : r.modes) all.insert(all.end(), m.begin(), m.end());
            z.add_c16(p + "modes", all, {r.modes.size(), r.modes[0].size()});
        }
        z.add_scalar(p + "seconds", rc.seconds);
    }
    z.write(path);
    return path;
}

bool envelope(const std::vector<ModeRecord>& recs_in, std::vector<double>& xg,
              std::vector<double>& env, std::vector<double>& fb) {
    std::vector<const ModeRecord*> recs;
    for (auto& r : recs_in) recs.push_back(&r);
    double lo = INFINITY, hi = -INFINITY;
    bool any = false;
    for (auto* r : recs)
        if (r->r.x.size() > 1) {
            any = true;
            lo = std::min(lo, r->r.x.front());
            hi = std::max(hi, r->r.x.back());
        }
    if (!any) return false;
    xg = linspace(lo, hi, 400);
    env.assign(400, -INFINITY);
    fb.assign(400, NAN);
    std::stable_sort(recs.begin(), recs.end(),
                     [](const ModeRecord* a, const ModeRecord* b) { return a->index < b->index; });
    for (auto* r : recs) {
        if (r->r.x.size() < 2) continue;
        for (int k = 0; k < 400; ++k) {
            double Ni = interp(xg[k], r->r.x, r->r.N, -INFINITY, -INFINITY);
            if (Ni > env[k]) { env[k] = Ni; fb[k] = r->r.mode.f_hz; }
        }
    }
    for (auto& e : env)
        if (!std::isfinite(e)) e = 0.0;
    return true;
}

void write_envelope_csv(const std::string& path, const std::vector<double>& x,
                        const std::vector<double>& env, const std::vector<double>& fb,
                        const std::vector<std::pair<std::string, std::string>>& meta) {
    FILE* f = fopen(path.c_str(), "w");
    if (!f) throw std::runtime_error("cannot write " + path);
    for (auto& kv : meta) fprintf(f, "# %s = %s\n", kv.first.c_str(), kv.second.c_str());
    fprintf(f, "x_m,N_envelope,f_most_amplified_Hz\n");
    for (size_t i = 0; i < x.size(); ++i) fprintf(f, "%.8e,%.6f,%.6e\n", x[i], env[i], fb[i]);
    fclose(f);
}

void save_npse(const std::string& path, const NPSEResult& r, const std::string& meta) {
    Npz z;
    z.add_str("meta", meta);
    z.add_f8("x", r.x);
    std::vector<long long> it(r.iters.begin(), r.iters.end());
    z.add_i8("iters", it);
    z.add_f8("nl_res", r.nl_res);
    z.add_scalar("f0_hz", r.f0_hz);
    z.add_scalar("beta0", r.beta0);
    std::vector<long long> md;
    for (auto& m : r.modes) { md.push_back(m.first); md.push_back(m.second); }
    z.add_i8("modes", md, {r.modes.size(), 2});
    for (auto& m : r.modes) {
        char sfx[32];
        snprintf(sfx, sizeof sfx, "_%d_%d", m.first, m.second);
        z.add_c16(std::string("alpha") + sfx, r.alpha.at(m));
        z.add_f8(std::string("u_max") + sfx, r.u_max.at(m));
        z.add_f8(std::string("T_max") + sfx, r.T_max.at(m));
        z.add_f8(std::string("p_wall") + sfx, r.p_wall.at(m));
        z.add_f8(std::string("N") + sfx, r.N.at(m));
    }
    z.write(path);
}

void save_baseflow(const std::string& path, const BaseFlow& bf) {
    Npz z;
    z.add_f8("x", bf.x);
    z.add_f8("y", bf.grid.y);
    z.add_f8("q", bf.q, {(size_t)bf.nx, (size_t)bf.nv, (size_t)bf.ny});
    std::vector<std::string> sp;
    for (int s = 0; s < bf.gas.ns; ++s) sp.push_back(species_name(bf.gas, s));
    z.add_strs("species", sp);
    const char* keys[] = {"u_e", "T_e", "Tv_e", "rho_e", "p_e", "mu_e", "a_e", "M_e",
                          "delta99", "delta_star", "theta", "Re_dstar", "Re_x",
                          "delta_ll", "T_w", "Tv_w", "p_w", "y_edge"};
    for (auto k : keys)
        if (bf.edge.count(k)) z.add_f8(k, bf.edge.at(k));
    z.write(path);
}

}  // namespace pse
