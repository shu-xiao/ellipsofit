// 測試用：在 Linux 上把 XP 版的讀檔結果印成 JSON，給 tests/test_xp_native_parser.py 和 Python io 逐點比對。
// 用法：parse_dump <檔案>；失敗時印 {"error": "..."}，結束碼 1。
#include <cstdio>
#include <string>
#include <vector>

#include "../src/wvase_dat.h"

static void put_str(const std::string& s) {
    std::putchar('"');
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') std::printf("\\%c", c);
        else if (c < 0x20) std::printf("\\u%04x", c);
        else std::putchar(c);
    }
    std::putchar('"');
}

static void put_arr(const char* name, const std::vector<double>& v) {
    std::printf(",\"%s\":[", name);
    for (size_t i = 0; i < v.size(); i++) std::printf(i ? ",%.17g" : "%.17g", v[i]);
    std::printf("]");
}

int main(int argc, char** argv) {
    if (argc != 2) { std::fprintf(stderr, "usage: parse_dump FILE\n"); return 2; }
    FILE* f = std::fopen(argv[1], "rb");
    if (!f) { std::fprintf(stderr, "cannot open\n"); return 2; }
    std::vector<unsigned char> buf;
    unsigned char tmp[65536];
    size_t k;
    while ((k = std::fread(tmp, 1, sizeof tmp, f)) > 0) buf.insert(buf.end(), tmp, tmp + k);
    std::fclose(f);

    efx::PsiDeltaData d;
    std::string err;
    if (!efx::parse_wvase_dat(buf.data(), buf.size(), d, err)) {
        std::printf("{\"error\":"); put_str(err); std::printf("}\n");
        return 1;
    }
    std::printf("{\"encoding\":"); put_str(d.encoding);
    std::printf(",\"unit\":"); put_str(d.unit);
    std::printf(",\"has_sigma\":%s", d.has_sigma ? "true" : "false");
    put_arr("wavelength", d.wavelength);
    put_arr("angles", d.angles);
    put_arr("psi", d.psi);
    put_arr("delta_wvase", d.delta_wvase);
    put_arr("delta_tmm", d.delta_tmm);
    put_arr("sigma_psi", d.sigma_psi);
    put_arr("sigma_delta", d.sigma_delta);
    std::printf("}\n");
    return 0;
}
