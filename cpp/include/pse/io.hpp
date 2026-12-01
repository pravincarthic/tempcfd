// Result output: NumPy .npz archives (readable with numpy.load) with the
// same keys as pse/io.py, and the N-factor envelope CSV.
#pragma once
#include "npse.hpp"
#include "solver.hpp"
#include <complex>
#include <string>
#include <vector>

namespace pse {

class Npz {
  public:
    void add_f8(const std::string& k, const std::vector<double>& v, std::vector<size_t> shape = {});
    void add_c16(const std::string& k, const std::vector<std::complex<double>>& v, std::vector<size_t> shape = {});
    void add_i8(const std::string& k, const std::vector<long long>& v, std::vector<size_t> shape = {});
    void add_scalar(const std::string& k, double v);
    void add_bool(const std::string& k, bool v);
    void add_int(const std::string& k, long long v);
    void add_str(const std::string& k, const std::string& v);
    void add_strs(const std::string& k, const std::vector<std::string>& v);
    void write(const std::string& path) const;
  private:
    std::vector<std::pair<std::string, std::string>> files;
    void add_raw(const std::string& k, const std::string& descr, const std::vector<size_t>& shape,
                 const void* data, size_t nbytes);
};

struct ModeRecord {
    int index = 0;
    double seconds = 0;
    PSEResult r;
};

std::string save_modes(const std::string& path, const std::vector<ModeRecord>& recs,
                       const std::string& meta_json);
// envelope on a 400-point grid; returns false when no mode has two stations
bool envelope(const std::vector<ModeRecord>& recs, std::vector<double>& xg,
              std::vector<double>& env, std::vector<double>& fbest);
void write_envelope_csv(const std::string& path, const std::vector<double>& x,
                        const std::vector<double>& env, const std::vector<double>& fb,
                        const std::vector<std::pair<std::string, std::string>>& meta);
void save_npse(const std::string& path, const NPSEResult& r, const std::string& meta_json);
void save_baseflow(const std::string& path, const BaseFlow& bf);

}  // namespace pse
