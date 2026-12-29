// WVASE Ψ/Δ 反射 .dat 讀檔（XP 測試版）
//
// 照 ellipsometry/core/io.py 的 _read_wvase_real（網頁 core.js readWvaseReal）移植：
//   r
//   VASEmethod[...]
//   Original[xxx.dat]
//   nm                                  ← 單位行（nm、eV、Å、µm、cm-1；沒有就當 nm）
//   <λ> <AOI> <Ψ> <Δ> [σΨ σΔ [%Depol σ%Depol]]
// 也收帶標籤的資料行「E λ AOI Ψ Δ σΨ σΔ」。編碼照 io._sniff_encoding：UTF-8（含 BOM）、
// UTF-16（有 BOM，或沒有 BOM 但一半位元組是 0）；換行 CRLF、LF、只有 CR 都行。
//
// 只用 C++ 標準容器與 C 函式（不用 iostream／thread），Linux 與 mingw-w64（XP）共用同一份。
#pragma once
#include <string>
#include <vector>

namespace efx {

struct PsiDeltaData {
    std::vector<double> wavelength;     // nm，由小到大
    std::vector<double> angles;         // 入射角（度），由小到大
    // 以下都是 [iw * angles.size() + ia]
    std::vector<double> psi;            // 度
    std::vector<double> delta_wvase;    // 度，檔案原值（WVASE 慣例，0–360）
    std::vector<double> delta_tmm;      // 度，內部慣例 Δ_tmm = 180° − Δ_WVASE，包到 [-180, 180)
    std::vector<double> sigma_psi;      // 檔案有 6 欄以上才有
    std::vector<double> sigma_delta;
    bool has_sigma = false;
    std::string unit = "nm";            // 檔頭單位行（正規化成小寫），沒有就是 nm
    std::string encoding = "utf-8";     // utf-8 / utf-8-sig / utf-16-le / utf-16-be
    std::string method;                 // VASEmethod[...] / RTmethod[...] 那一行（顯示用）
    size_t n_rows = 0;                  // 讀到的資料行數

    size_t nw() const { return wavelength.size(); }
    size_t na() const { return angles.size(); }
};

// bytes：整個檔案的原始位元組。成功回傳 true；失敗回傳 false，err 是 UTF-8 中文說明。
bool parse_wvase_dat(const unsigned char* bytes, size_t n, PsiDeltaData& out, std::string& err);

// 編碼偵測與解碼（io._sniff_encoding、core.js normalizeTextBytes 同規則），結果一律是 UTF-8、換行 \n
std::string sniff_encoding(const unsigned char* bytes, size_t n);
std::string decode_to_utf8(const unsigned char* bytes, size_t n, const std::string& encoding);

}  // namespace efx
