// Minimal JSON value with insertion-ordered objects (parse, dump, merge).
#pragma once
#include <cmath>
#include <cstdio>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace pse {

struct Json {
    enum T { NUL, BOOL, NUM, STR, ARR, OBJ } t = NUL;
    bool b = false;
    double n = 0;
    std::string s;
    std::vector<Json> a;
    std::vector<std::pair<std::string, Json>> o;

    Json() {}
    Json(std::nullptr_t) {}
    Json(bool v) : t(BOOL), b(v) {}
    Json(double v) : t(NUM), n(v) {}
    Json(int v) : t(NUM), n(v) {}
    Json(long v) : t(NUM), n((double)v) {}
    Json(const char* v) : t(STR), s(v) {}
    Json(const std::string& v) : t(STR), s(v) {}
    static Json array() { Json j; j.t = ARR; return j; }
    static Json object() { Json j; j.t = OBJ; return j; }

    bool is_null() const { return t == NUL; }
    bool has(const std::string& k) const {
        for (auto& p : o) if (p.first == k) return true;
        return false;
    }
    const Json& operator[](const std::string& k) const {
        for (auto& p : o) if (p.first == k) return p.second;
        static Json nul;
        return nul;
    }
    Json& operator[](const std::string& k) {
        if (t == NUL) t = OBJ;
        for (auto& p : o) if (p.first == k) return p.second;
        o.push_back({k, Json()});
        return o.back().second;
    }
    double num() const {
        if (t == NUM) return n;
        if (t == BOOL) return b;
        throw std::runtime_error("json: number expected");
    }
    int integer() const { return (int)std::llround(num()); }
    bool boolean() const {
        if (t == BOOL) return b;
        if (t == NUM) return n != 0;
        return false;
    }
    const std::string& str() const {
        if (t != STR) throw std::runtime_error("json: string expected");
        return s;
    }
    void push(const Json& v) { t = ARR; a.push_back(v); }

    // ------------------------------------------------------------- parse
    static Json parse(const std::string& txt) {
        size_t i = 0;
        Json v = parse_v(txt, i);
        ws(txt, i);
        if (i != txt.size()) throw std::runtime_error("json: trailing characters");
        return v;
    }
    static void ws(const std::string& x, size_t& i) {
        while (i < x.size() && (x[i] == ' ' || x[i] == '\n' || x[i] == '\t' || x[i] == '\r')) ++i;
    }
    static std::string pstr(const std::string& x, size_t& i) {
        std::string out;
        ++i;
        while (i < x.size() && x[i] != '"') {
            char c = x[i++];
            if (c == '\\') {
                char e = x[i++];
                switch (e) {
                    case 'n': out += '\n'; break;
                    case 't': out += '\t'; break;
                    case 'r': out += '\r'; break;
                    case 'b': out += '\b'; break;
                    case 'f': out += '\f'; break;
                    case 'u': {
                        unsigned cp = std::stoul(x.substr(i, 4), nullptr, 16);
                        i += 4;
                        if (cp < 0x80) out += (char)cp;
                        else if (cp < 0x800) { out += (char)(0xC0 | (cp >> 6)); out += (char)(0x80 | (cp & 63)); }
                        else { out += (char)(0xE0 | (cp >> 12)); out += (char)(0x80 | ((cp >> 6) & 63)); out += (char)(0x80 | (cp & 63)); }
                        break;
                    }
                    default: out += e;
                }
            } else out += c;
        }
        ++i;
        return out;
    }
    static Json parse_v(const std::string& x, size_t& i) {
        ws(x, i);
        if (i >= x.size()) throw std::runtime_error("json: unexpected end");
        char c = x[i];
        if (c == '{') {
            Json j = object();
            ++i;
            ws(x, i);
            if (x[i] == '}') { ++i; return j; }
            while (true) {
                ws(x, i);
                std::string k = pstr(x, i);
                ws(x, i);
                if (x[i++] != ':') throw std::runtime_error("json: ':' expected");
                Json v = parse_v(x, i);
                j[k] = v;
                ws(x, i);
                if (x[i] == ',') { ++i; continue; }
                if (x[i] == '}') { ++i; return j; }
                throw std::runtime_error("json: ',' or '}' expected");
            }
        }
        if (c == '[') {
            Json j = array();
            ++i;
            ws(x, i);
            if (x[i] == ']') { ++i; return j; }
            while (true) {
                j.a.push_back(parse_v(x, i));
                ws(x, i);
                if (x[i] == ',') { ++i; continue; }
                if (x[i] == ']') { ++i; return j; }
                throw std::runtime_error("json: ',' or ']' expected");
            }
        }
        if (c == '"') return Json(pstr(x, i));
        if (x.compare(i, 4, "true") == 0) { i += 4; return Json(true); }
        if (x.compare(i, 5, "false") == 0) { i += 5; return Json(false); }
        if (x.compare(i, 4, "null") == 0) { i += 4; return Json(); }
        if (x.compare(i, 3, "NaN") == 0) { i += 3; return Json(NAN); }
        if (x.compare(i, 8, "Infinity") == 0) { i += 8; return Json(INFINITY); }
        if (x.compare(i, 9, "-Infinity") == 0) { i += 9; return Json(-INFINITY); }
        char* e;
        double v = strtod(x.c_str() + i, &e);
        if (e == x.c_str() + i) throw std::runtime_error("json: bad value");
        i = e - x.c_str();
        return Json(v);
    }

    // -------------------------------------------------------------- dump
    static std::string esc(const std::string& v) {
        std::string o = "\"";
        for (char c : v) {
            if (c == '"') o += "\\\"";
            else if (c == '\\') o += "\\\\";
            else if (c == '\n') o += "\\n";
            else if (c == '\t') o += "\\t";
            else o += c;
        }
        return o + "\"";
    }
    static std::string fmt(double v) {
        if (std::isnan(v)) return "NaN";
        if (std::isinf(v)) return v > 0 ? "Infinity" : "-Infinity";
        if (v == std::floor(v) && std::fabs(v) < 1e15) {
            char b[64];
            snprintf(b, sizeof b, "%.1f", v);
            return b;
        }
        char b[64];
        snprintf(b, sizeof b, "%.17g", v);
        return b;
    }
    std::string dump(int indent = -1, int lvl = 0) const {
        std::string pad = indent >= 0 ? "\n" + std::string((lvl + 1) * indent, ' ') : "";
        std::string end = indent >= 0 ? "\n" + std::string(lvl * indent, ' ') : "";
        std::string sep = indent >= 0 ? "," : ", ";
        switch (t) {
            case NUL: return "null";
            case BOOL: return b ? "true" : "false";
            case NUM: return fmt(n);
            case STR: return esc(s);
            case ARR: {
                if (a.empty()) return "[]";
                std::string r = "[";
                for (size_t k = 0; k < a.size(); ++k)
                    r += (k ? sep : "") + pad + a[k].dump(indent, lvl + 1);
                return r + end + "]";
            }
            case OBJ: {
                if (o.empty()) return "{}";
                std::string r = "{";
                for (size_t k = 0; k < o.size(); ++k)
                    r += (k ? sep : "") + pad + esc(o[k].first) + ": " + o[k].second.dump(indent, lvl + 1);
                return r + end + "}";
            }
        }
        return "null";
    }
};

// recursive dict merge (config.py _merge)
inline Json merge(const Json& base, const Json& over) {
    if (over.t != Json::OBJ) return base;
    Json out = base;
    for (auto& kv : over.o) {
        if (kv.second.t == Json::OBJ && out[kv.first].t == Json::OBJ)
            out[kv.first] = merge(out[kv.first], kv.second);
        else
            out[kv.first] = kv.second;
    }
    return out;
}

}  // namespace pse
