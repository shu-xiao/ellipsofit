// WVASE Ψ/Δ 反射 .dat 讀檔，見 wvase_dat.h。規則逐條對照 ellipsometry/core/io.py。
#include "wvase_dat.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace efx {

namespace {

const double HC_EVNM = 1239.841984;  // ellipsometry.core.units.HC_eVnm

// ---------------------------------------------------------------- 編碼
void append_utf8(std::string& s, unsigned cp) {
    if (cp < 0x80) {
        s += (char)cp;
    } else if (cp < 0x800) {
        s += (char)(0xC0 | (cp >> 6));
        s += (char)(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        s += (char)(0xE0 | (cp >> 12));
        s += (char)(0x80 | ((cp >> 6) & 0x3F));
        s += (char)(0x80 | (cp & 0x3F));
    } else {
        s += (char)(0xF0 | (cp >> 18));
        s += (char)(0x80 | ((cp >> 12) & 0x3F));
        s += (char)(0x80 | ((cp >> 6) & 0x3F));
        s += (char)(0x80 | (cp & 0x3F));
    }
}

// ---------------------------------------------------------------- 字串小工具
bool is_space(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f'; }

std::string strip(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && is_space(s[a])) a++;
    while (b > a && is_space(s[b - 1])) b--;
    return s.substr(a, b - a);
}

std::vector<std::string> split_ws(const std::string& s) {
    std::vector<std::string> out;
    size_t i = 0, n = s.size();
    while (i < n) {
        while (i < n && is_space(s[i])) i++;
        size_t j = i;
        while (j < n && !is_space(s[j])) j++;
        if (j > i) out.push_back(s.substr(i, j - i));
        i = j;
    }
    return out;
}

// ASCII 小寫，加上 Å→å、Μ→μ（Python str.lower 對單位行會碰到的非 ASCII 字）
std::string lower(const std::string& s) {
    std::string r;
    for (size_t i = 0; i < s.size(); i++) {
        unsigned char c = (unsigned char)s[i];
        if (c >= 'A' && c <= 'Z') {
            r += (char)(c + 32);
        } else if (c == 0xC3 && i + 1 < s.size() && (unsigned char)s[i + 1] == 0x85) {
            r += "\xC3\xA5"; i++;
        } else if (c == 0xCE && i + 1 < s.size() && (unsigned char)s[i + 1] == 0x9C) {
            r += "\xCE\xBC"; i++;
        } else {
            r += (char)c;
        }
    }
    return r;
}

// Python float()：整段都要是數字（strtod 吃完整個字串）
bool to_double(const std::string& s, double& v) {
    if (s.empty()) return false;
    const char* b = s.c_str();
    char* e = nullptr;
    v = std::strtod(b, &e);
    return e != b && *e == '\0';
}

bool contains(const std::string& s, const char* sub) { return s.find(sub) != std::string::npos; }

// ---------------------------------------------------------------- 單位
// io._UNIT_TO_NM；回傳 0 = 不認得
int unit_kind(const std::string& u) {
    // 1 nm、2 Å、3 µm、4 eV、5 cm⁻¹
    static const char* nm[] = {"nm"};
    static const char* ang[] = {"a", "\xC3\xA5", "angstrom", "angstroms", "ang"};
    static const char* um[] = {"um", "\xC2\xB5m", "\xCE\xBCm", "micron", "microns"};
    static const char* ev[] = {"ev"};
    static const char* wn[] = {"cm-1", "1/cm", "cm^-1", "cm\xE2\x81\xBB\xC2\xB9", "wavenumber", "wavenumbers"};
    struct G { const char** v; size_t n; int k; } gs[] = {
        {nm, 1, 1}, {ang, 5, 2}, {um, 5, 3}, {ev, 1, 4}, {wn, 6, 5}};
    for (const G& g : gs)
        for (size_t i = 0; i < g.n; i++)
            if (u == g.v[i]) return g.k;
    return 0;
}

double unit_to_nm(double x, int kind) {
    switch (kind) {
        case 2: return x / 10.0;
        case 3: return x * 1000.0;
        case 4: return HC_EVNM / x;
        case 5: return 1e7 / x;
        default: return x;
    }
}

bool is_file_tag(const std::string& u) {
    static const char* tags[] = {"r", "t", "rt", "e", "dpole", "pt", "st"};
    for (const char* t : tags)
        if (u == t) return true;
    return false;
}

// io._header_lines：最多 20 行，遇到數字開頭或 E/dpolE/pT 資料行就停
std::vector<std::string> header_lines(const std::vector<std::string>& lines) {
    std::vector<std::string> out;
    size_t m = std::min<size_t>(lines.size(), 20);
    for (size_t i = 0; i < m; i++) {
        std::vector<std::string> p = split_ws(lines[i]);
        if (p.empty()) continue;
        std::string f = lower(p[0]);
        if (p.size() >= 3 && (f == "e" || f == "dpole" || f == "pt" || f == "st" || f == "t")) break;
        double v;
        if (to_double(p[0], v)) break;
        out.push_back(lines[i]);
    }
    return out;
}

// io.wvase_unit
bool wvase_unit(const std::vector<std::string>& head, std::string& unit, std::string& err) {
    bool first = true;
    for (const std::string& line : head) {
        std::string t = strip(line);
        if (t.empty()) continue;
        bool is_first = first;
        first = false;
        if (contains(t, "[") || split_ws(t).size() != 1) continue;
        std::string u = lower(t);
        if (is_file_tag(u)) continue;
        if (unit_kind(u)) { unit = u; return true; }
        if (is_first) continue;  // 第一行是樣品名
        err = "不認得的單位行「" + t + "」：可用 nm、eV、Å（A）、µm（um）、cm-1";
        return false;
    }
    unit = "nm";
    return true;
}

bool allclose(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); i++)
        if (!(std::fabs(a[i] - b[i]) <= 1e-8 + 1e-5 * std::fabs(b[i]))) return false;
    return true;
}

std::string fmt_num(double x) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%g", x);
    return buf;
}

}  // namespace

// ------------------------------------------------------------------ 公開函式

std::string sniff_encoding(const unsigned char* u, size_t n) {
    if (n >= 2 && ((u[0] == 0xFF && u[1] == 0xFE) || (u[0] == 0xFE && u[1] == 0xFF)))
        return u[0] == 0xFF ? "utf-16-le" : "utf-16-be";   // Python 回 'utf-16'（看 BOM 決定位元組順序）
    if (n >= 3 && u[0] == 0xEF && u[1] == 0xBB && u[2] == 0xBF) return "utf-8-sig";
    size_t m = std::min<size_t>(n, 512) & ~(size_t)1, half = m / 2;
    if (half >= 2) {
        size_t even = 0, odd = 0;
        for (size_t i = 0; i < m; i += 2) {
            if (u[i] == 0) even++;
            if (u[i + 1] == 0) odd++;
        }
        if (odd > 0.4 * half && even < 0.1 * half) return "utf-16-le";
        if (even > 0.4 * half && odd < 0.1 * half) return "utf-16-be";
    }
    return "utf-8";
}

std::string decode_to_utf8(const unsigned char* u, size_t n, const std::string& enc) {
    std::string s;
    if (enc == "utf-16-le" || enc == "utf-16-be") {
        bool le = enc == "utf-16-le";
        size_t i = 0;
        if (n >= 2 && ((le && u[0] == 0xFF && u[1] == 0xFE) || (!le && u[0] == 0xFE && u[1] == 0xFF))) i = 2;
        s.reserve(n / 2);
        while (i + 1 < n) {
            unsigned w = le ? (u[i] | (u[i + 1] << 8)) : ((u[i] << 8) | u[i + 1]);
            i += 2;
            if (w >= 0xD800 && w <= 0xDBFF) {
                if (i + 1 < n) {
                    unsigned w2 = le ? (u[i] | (u[i + 1] << 8)) : ((u[i] << 8) | u[i + 1]);
                    if (w2 >= 0xDC00 && w2 <= 0xDFFF) {
                        i += 2;
                        append_utf8(s, 0x10000 + ((w - 0xD800) << 10) + (w2 - 0xDC00));
                    }
                }
                continue;  // 不成對的代理字元：照 Python errors='ignore' 丟掉
            }
            if (w >= 0xDC00 && w <= 0xDFFF) continue;
            append_utf8(s, w);
        }
    } else {
        size_t i = (enc == "utf-8-sig") ? 3 : 0;
        s.assign((const char*)u + i, n - i);
    }
    // 換行統一成 \n（Python universal newlines）
    std::string r;
    r.reserve(s.size());
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] == '\r') {
            r += '\n';
            if (i + 1 < s.size() && s[i + 1] == '\n') i++;
        } else {
            r += s[i];
        }
    }
    return r;
}

bool parse_wvase_dat(const unsigned char* bytes, size_t n, PsiDeltaData& out, std::string& err) {
    out = PsiDeltaData();
    out.encoding = sniff_encoding(bytes, n);
    std::string text = decode_to_utf8(bytes, n, out.encoding);

    std::vector<std::string> lines;
    {
        size_t a = 0;
        for (size_t i = 0; i <= text.size(); i++) {
            if (i == text.size() || text[i] == '\n') {
                if (i > a || i < text.size()) lines.push_back(text.substr(a, i - a));
                a = i + 1;
            }
        }
    }

    // io._detect_format：前 50 行要有 VASEmethod[ 或 RTmethod[
    bool is_real = false, has_t_tag = false;
    for (size_t i = 0; i < std::min<size_t>(lines.size(), 50); i++) {
        if (contains(lines[i], "VASEmethod[") || contains(lines[i], "RTmethod[")) {
            if (!is_real) out.method = strip(lines[i]);
            is_real = true;
        }
    }
    if (!is_real) {
        err = "這不是 WVASE 匯出的 Ψ/Δ .dat（前 50 行找不到 VASEmethod[ 或 RTmethod[）。"
              "XP 測試版只讀 WVASE 原始 .dat；長格式（AOI = 65）、寬格式（Psi_65）之後再加。";
        return false;
    }
    if (out.method.size() > 200) out.method = out.method.substr(0, 200) + "…";

    // ---- 資料行（io._read_wvase_real）
    std::vector<std::vector<double> > rows;
    for (const std::string& raw : lines) {
        std::string line = strip(raw);
        if (line.empty()) continue;
        std::vector<std::string> parts = split_ws(line);
        std::string tag = lower(parts[0]);
        if (tag == "e" || tag == "dpole") {
            std::vector<double> vals;
            bool ok = true;
            for (size_t k = 1; k < parts.size() && ok; k++) {
                double v;
                ok = to_double(parts[k], v);
                vals.push_back(v);
            }
            if (!ok) continue;
            if (tag == "e" && vals.size() >= 4) rows.push_back(vals);
            continue;  // dpolE 行：測試版不畫退偏，略過
        }
        if ((tag == "pt" || tag == "st" || tag == "t") && parts.size() >= 3) has_t_tag = true;
        double v0;
        if (!to_double(parts[0], v0)) continue;
        if (parts.size() < 4) continue;
        std::vector<double> vals;
        bool ok = true;
        for (size_t k = 0; k < parts.size() && ok; k++) {
            double v;
            ok = to_double(parts[k], v);
            vals.push_back(v);
        }
        if (!ok) continue;
        rows.push_back(vals);
    }
    if (rows.empty()) {
        err = has_t_tag ? "這是穿透率（pT/sT/uT）檔，XP 測試版只讀反射 Ψ/Δ 檔。"
                        : "找不到任何數據行（每行至少要有 波長 AOI Ψ Δ 四個數字）。";
        return false;
    }
    out.n_rows = rows.size();

    size_t min_cols = rows[0].size();
    for (const std::vector<double>& r : rows) min_cols = std::min(min_cols, r.size());
    out.has_sigma = min_cols >= 6;

    int kind = 1;
    if (!wvase_unit(header_lines(lines), out.unit, err)) return false;
    kind = unit_kind(out.unit);
    if (kind != 1) {
        for (std::vector<double>& r : rows) {
            if (!(r[0] > 0)) {
                err = "單位是 " + out.unit + " 時，第一欄不能有 0 或負值";
                return false;
            }
            r[0] = unit_to_nm(r[0], kind);
        }
    }

    // ---- 依 AOI 分組（io：np.unique 後排序，以第一個 AOI 的波長為基準）
    std::vector<double> aois;
    for (const std::vector<double>& r : rows) aois.push_back(r[1]);
    std::sort(aois.begin(), aois.end());
    aois.erase(std::unique(aois.begin(), aois.end()), aois.end());
    out.angles = aois;
    const size_t na = aois.size();

    std::vector<std::vector<size_t> > groups(na);
    for (size_t i = 0; i < rows.size(); i++) {
        size_t j = std::lower_bound(aois.begin(), aois.end(), rows[i][1]) - aois.begin();
        groups[j].push_back(i);
    }
    for (size_t j = 0; j < na; j++) {
        std::vector<size_t>& g = groups[j];
        std::stable_sort(g.begin(), g.end(), [&](size_t a, size_t b) { return rows[a][0] < rows[b][0]; });
    }
    for (size_t i : groups[0]) out.wavelength.push_back(rows[i][0]);
    const size_t nw = out.wavelength.size();

    out.psi.assign(nw * na, 0.0);
    out.delta_wvase.assign(nw * na, 0.0);
    out.delta_tmm.assign(nw * na, 0.0);
    if (out.has_sigma) {
        out.sigma_psi.assign(nw * na, 0.0);
        out.sigma_delta.assign(nw * na, 0.0);
    }
    for (size_t j = 0; j < na; j++) {
        std::vector<double> w;
        for (size_t i : groups[j]) w.push_back(rows[i][0]);
        if (!allclose(w, out.wavelength)) {
            err = "AOI=" + fmt_num(aois[j]) + "° 的波長與第一個 AOI 不一致 (Nw=" +
                  fmt_num((double)w.size()) + " vs " + fmt_num((double)nw) + ")";
            return false;
        }
        for (size_t k = 0; k < nw; k++) {
            const std::vector<double>& r = rows[groups[j][k]];
            size_t idx = k * na + j;
            out.psi[idx] = r[2];
            out.delta_wvase[idx] = r[3];
            // Python：(180 - Δ + 180) % 360 - 180，% 取地板（結果在 [-180, 180)）
            double t = 360.0 - r[3];
            t = t - 360.0 * std::floor(t / 360.0);
            out.delta_tmm[idx] = t - 180.0;
            if (out.has_sigma) {
                out.sigma_psi[idx] = r[4];
                out.sigma_delta[idx] = r[5];
            }
        }
    }
    return true;
}

}  // namespace efx
