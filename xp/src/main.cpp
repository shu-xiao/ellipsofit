// ellipsofit XP 測試版：開 WVASE Ψ/Δ .dat、畫 Ψ、Δ 對波長，並顯示這台電腦的診斷資訊。
// 目的是在 Windows XP SP3 32 位元（儀器電腦）上確認：視窗、DirectX 9、內嵌中文字型、開檔對話框都正常。
// 擬合核心不在這一版。
//
// 建置見 xp/build.sh：mingw-w64 i686、win32 執行緒模型、全靜態，不用 iostream／std::thread（會用到 Vista 以後的 API）。
#include <windows.h>
#include <commdlg.h>
#include <shellapi.h>
#include <psapi.h>
#include <d3d9.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "imgui.h"
#include "imgui_impl_dx9.h"
#include "imgui_impl_win32.h"
#include "implot.h"

#include "resource.h"
#include "wvase_dat.h"

#ifndef EFX_VERSION
#define EFX_VERSION "dev"
#endif

extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND hWnd, UINT msg, WPARAM wParam, LPARAM lParam);

namespace {

// ------------------------------------------------------------------ D3D9
LPDIRECT3D9 g_d3d = nullptr;
LPDIRECT3DDEVICE9 g_dev = nullptr;
D3DPRESENT_PARAMETERS g_pp = {};
bool g_device_lost = false;
UINT g_resize_w = 0, g_resize_h = 0;
std::string g_vp_mode;            // 實際用到的頂點處理模式
std::wstring g_dropped;           // 拖放進來、還沒開的檔

std::string hr_text(HRESULT hr) {
    char b[32];
    std::snprintf(b, sizeof b, "0x%08lX", (unsigned long)hr);
    return b;
}

// 依序試硬體、混合、軟體頂點處理（Intel GMA 這類沒有硬體 T&L 的顯示晶片只能用軟體）
bool create_device(HWND hwnd, std::string& err) {
    g_d3d = Direct3DCreate9(D3D_SDK_VERSION);
    if (!g_d3d) {
        err = "Direct3DCreate9 失敗：這台電腦可能沒有 DirectX 9.0c 執行環境。";
        return false;
    }
    ZeroMemory(&g_pp, sizeof g_pp);
    g_pp.Windowed = TRUE;
    g_pp.SwapEffect = D3DSWAPEFFECT_DISCARD;
    g_pp.BackBufferFormat = D3DFMT_UNKNOWN;
    g_pp.EnableAutoDepthStencil = FALSE;
    g_pp.PresentationInterval = D3DPRESENT_INTERVAL_ONE;
    struct Try { DWORD flag; const char* name; } tries[] = {
        {D3DCREATE_HARDWARE_VERTEXPROCESSING, "硬體頂點處理"},
        {D3DCREATE_MIXED_VERTEXPROCESSING, "混合頂點處理"},
        {D3DCREATE_SOFTWARE_VERTEXPROCESSING, "軟體頂點處理"},
    };
    HRESULT last = S_OK;
    for (const Try& t : tries) {
        last = g_d3d->CreateDevice(D3DADAPTER_DEFAULT, D3DDEVTYPE_HAL, hwnd, t.flag, &g_pp, &g_dev);
        if (SUCCEEDED(last)) {
            g_vp_mode = t.name;
            return true;
        }
    }
    err = "建立 DirectX 9 裝置失敗（" + hr_text(last) + "）。若是透過遠端桌面連線，請在電腦本機上直接執行。";
    return false;
}

void cleanup_device() {
    if (g_dev) { g_dev->Release(); g_dev = nullptr; }
    if (g_d3d) { g_d3d->Release(); g_d3d = nullptr; }
}

void reset_device() {
    ImGui_ImplDX9_InvalidateDeviceObjects();
    HRESULT hr = g_dev->Reset(&g_pp);
    if (hr == D3DERR_DEVICELOST) g_device_lost = true;
    ImGui_ImplDX9_CreateDeviceObjects();
}

LRESULT WINAPI wnd_proc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    if (ImGui_ImplWin32_WndProcHandler(hwnd, msg, wp, lp)) return true;
    switch (msg) {
        case WM_SIZE:
            if (wp == SIZE_MINIMIZED) return 0;
            g_resize_w = (UINT)LOWORD(lp);
            g_resize_h = (UINT)HIWORD(lp);
            return 0;
        case WM_DROPFILES: {
            HDROP drop = (HDROP)wp;
            wchar_t buf[MAX_PATH * 4];
            if (DragQueryFileW(drop, 0, buf, (UINT)(sizeof buf / sizeof buf[0]))) g_dropped = buf;
            DragFinish(drop);
            return 0;
        }
        case WM_SYSCOMMAND:
            if ((wp & 0xfff0) == SC_KEYMENU) return 0;
            break;
        case WM_DESTROY:
            PostQuitMessage(0);
            return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

// ------------------------------------------------------------------ 字串
std::string to_utf8(const std::wstring& w) {
    if (w.empty()) return std::string();
    int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), nullptr, 0, nullptr, nullptr);
    std::string s(n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), (int)w.size(), &s[0], n, nullptr, nullptr);
    return s;
}

std::wstring exe_dir() {
    wchar_t buf[MAX_PATH * 4];
    DWORD n = GetModuleFileNameW(nullptr, buf, (DWORD)(sizeof buf / sizeof buf[0]));
    std::wstring p(buf, n);
    size_t k = p.find_last_of(L"\\/");
    return k == std::wstring::npos ? std::wstring(L".") : p.substr(0, k);
}

// ------------------------------------------------------------------ 資料
struct Loaded {
    bool ok = false;
    std::string path_utf8;
    std::string error;
    efx::PsiDeltaData d;
    // 畫圖用：每個入射角一條
    std::vector<std::vector<double> > psi, delta;
    std::vector<std::string> labels;
    double load_ms = 0;
};
Loaded g_data;
bool g_fit_next = true;   // 剛開新檔：兩張圖都縮放到全部資料

void load_file(const std::wstring& path) {
    Loaded L;
    L.path_utf8 = to_utf8(path);
    LARGE_INTEGER f, t0, t1;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t0);
    FILE* fp = _wfopen(path.c_str(), L"rb");
    if (!fp) {
        L.error = "打不開這個檔案（被別的程式占用，或沒有讀取權限）。";
        g_data = L;
        return;
    }
    std::vector<unsigned char> buf;
    unsigned char tmp[65536];
    size_t k;
    while ((k = fread(tmp, 1, sizeof tmp, fp)) > 0) {
        buf.insert(buf.end(), tmp, tmp + k);
        if (buf.size() > 64u * 1024 * 1024) break;
    }
    fclose(fp);
    if (buf.size() > 64u * 1024 * 1024) {
        L.error = "檔案超過 64 MB，不像是 Ψ/Δ 資料檔。";
        g_data = L;
        return;
    }
    if (efx::parse_wvase_dat(buf.data(), buf.size(), L.d, L.error)) {
        L.ok = true;
        const size_t nw = L.d.nw(), na = L.d.na();
        L.psi.assign(na, std::vector<double>(nw));
        L.delta.assign(na, std::vector<double>(nw));
        for (size_t j = 0; j < na; j++) {
            for (size_t i = 0; i < nw; i++) {
                L.psi[j][i] = L.d.psi[i * na + j];
                L.delta[j][i] = L.d.delta_wvase[i * na + j];
            }
            char b[32];
            std::snprintf(b, sizeof b, "%g°", L.d.angles[j]);
            L.labels.push_back(b);
        }
    }
    QueryPerformanceCounter(&t1);
    L.load_ms = 1000.0 * (double)(t1.QuadPart - t0.QuadPart) / (double)f.QuadPart;
    g_data = L;
    g_fit_next = true;
}

void open_dialog(HWND hwnd) {
    wchar_t file[MAX_PATH * 4] = L"";
    OPENFILENAMEW ofn;
    ZeroMemory(&ofn, sizeof ofn);
    ofn.lStructSize = sizeof ofn;
    ofn.hwndOwner = hwnd;
    ofn.lpstrFilter = L"WVASE \x8CC7\x6599 (*.dat)\0*.dat\0\x6240\x6709\x6A94\x6848 (*.*)\0*.*\0";  // 資料、所有檔案
    ofn.lpstrFile = file;
    ofn.nMaxFile = (DWORD)(sizeof file / sizeof file[0]);
    ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_HIDEREADONLY | OFN_EXPLORER;
    if (GetOpenFileNameW(&ofn)) load_file(file);
}

// ------------------------------------------------------------------ 診斷
struct Diag {
    std::string windows, adapter, driver, caps, font;
    double font_ms = 0;
};
Diag g_diag;

void fill_static_diag(bool font_ok, size_t font_bytes) {
    OSVERSIONINFOEXW v;
    ZeroMemory(&v, sizeof v);
    v.dwOSVersionInfoSize = sizeof v;
    GetVersionExW((OSVERSIONINFOW*)&v);
    char b[256];
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    std::snprintf(b, sizeof b, "Windows %lu.%lu build %lu %s，SP %u.%u，%lu 顆 CPU，SSE2 %s",
                  v.dwMajorVersion, v.dwMinorVersion, v.dwBuildNumber, to_utf8(v.szCSDVersion).c_str(),
                  v.wServicePackMajor, v.wServicePackMinor, si.dwNumberOfProcessors,
                  IsProcessorFeaturePresent(PF_XMMI64_INSTRUCTIONS_AVAILABLE) ? "有" : "沒有");
    g_diag.windows = b;

    D3DADAPTER_IDENTIFIER9 id;
    if (SUCCEEDED(g_d3d->GetAdapterIdentifier(D3DADAPTER_DEFAULT, 0, &id))) {
        g_diag.adapter = id.Description;  // ANSI（系統字碼頁）；顯示卡名稱通常是英文
        std::snprintf(b, sizeof b, "%s %u.%u.%u.%u", id.Driver,
                      HIWORD(id.DriverVersion.HighPart), LOWORD(id.DriverVersion.HighPart),
                      HIWORD(id.DriverVersion.LowPart), LOWORD(id.DriverVersion.LowPart));
        g_diag.driver = b;
    }
    D3DCAPS9 caps;
    if (SUCCEEDED(g_dev->GetDeviceCaps(&caps))) {
        std::snprintf(b, sizeof b, "%s；最大貼圖 %lux%lu；VS %lu.%lu、PS %lu.%lu",
                      g_vp_mode.c_str(), caps.MaxTextureWidth, caps.MaxTextureHeight,
                      (caps.VertexShaderVersion >> 8) & 0xFF, caps.VertexShaderVersion & 0xFF,
                      (caps.PixelShaderVersion >> 8) & 0xFF, caps.PixelShaderVersion & 0xFF);
        g_diag.caps = b;
    }
    std::snprintf(b, sizeof b, "%s（內嵌 Noto Sans CJK TC 子集 %.2f MB）",
                  font_ok ? "已載入" : "載入失敗，改用內建英文字型", font_bytes / 1e6);
    g_diag.font = b;
}

std::string memory_line() {
    char b[160];
    PROCESS_MEMORY_COUNTERS pmc;
    ZeroMemory(&pmc, sizeof pmc);
    pmc.cb = sizeof pmc;
    GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof pmc);
    MEMORYSTATUSEX ms;
    ZeroMemory(&ms, sizeof ms);
    ms.dwLength = sizeof ms;
    GlobalMemoryStatusEx(&ms);
    std::snprintf(b, sizeof b, "本程式 %.1f MB（峰值 %.1f MB）；系統可用 %.0f / %.0f MB",
                  pmc.WorkingSetSize / 1048576.0, pmc.PeakWorkingSetSize / 1048576.0,
                  ms.ullAvailPhys / 1048576.0, ms.ullTotalPhys / 1048576.0);
    return b;
}

std::string diag_text() {
    std::string s;
    s += "ellipsofit XP 測試版 " EFX_VERSION "\r\n";
    s += "系統：" + g_diag.windows + "\r\n";
    s += "顯示卡：" + g_diag.adapter + "\r\n";
    s += "驅動：" + g_diag.driver + "\r\n";
    s += "Direct3D 9：" + g_diag.caps + "\r\n";
    s += "字型：" + g_diag.font + "\r\n";
    s += "記憶體：" + memory_line() + "\r\n";
    char b[96];
    std::snprintf(b, sizeof b, "畫面：%.0f FPS\r\n", ImGui::GetIO().Framerate);
    s += b;
    if (g_data.ok) {
        std::snprintf(b, sizeof b, "資料：%u 個波長 × %u 個角度，讀檔 %.1f ms\r\n",
                      (unsigned)g_data.d.nw(), (unsigned)g_data.d.na(), g_data.load_ms);
        s += b;
    } else if (!g_data.error.empty()) {
        s += "讀檔錯誤：" + g_data.error + "\r\n";
    }
    return s;
}

bool save_diag(std::wstring& where) {
    where = exe_dir() + L"\\ellipsofit-xp-diag.txt";
    FILE* fp = _wfopen(where.c_str(), L"wb");
    if (!fp) return false;
    std::string s = "\xEF\xBB\xBF" + diag_text();   // UTF-8 BOM：XP 記事本才認得中文
    fwrite(s.data(), 1, s.size(), fp);
    fclose(fp);
    return true;
}

// ------------------------------------------------------------------ 畫面
void draw_ui(HWND hwnd) {
    static std::string save_msg;
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(vp->WorkPos);
    ImGui::SetNextWindowSize(vp->WorkSize);
    ImGui::Begin("main", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                                      ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoBringToFrontOnFocus);

    if (ImGui::Button("開啟 .dat 檔…")) open_dialog(hwnd);
    ImGui::SameLine();
    if (g_data.path_utf8.empty())
        ImGui::TextDisabled("也可以把檔案拖進這個視窗，或拖到 exe 圖示上");
    else
        ImGui::TextUnformatted(g_data.path_utf8.c_str());

    if (!g_data.error.empty()) {
        ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(1.0f, 0.45f, 0.4f, 1.0f));
        ImGui::TextWrapped("%s", g_data.error.c_str());
        ImGui::PopStyleColor();
    }
    if (g_data.ok) {
        const efx::PsiDeltaData& d = g_data.d;
        std::string angs;
        for (size_t j = 0; j < d.na(); j++) angs += (j ? "、" : "") + g_data.labels[j];
        ImGui::Text("%u 個波長（%.1f–%.1f nm）× 入射角 %s；單位行 %s；編碼 %s；%s；讀檔 %.1f ms",
                    (unsigned)d.nw(), d.wavelength.front(), d.wavelength.back(), angs.c_str(), d.unit.c_str(),
                    d.encoding.c_str(), d.has_sigma ? "有 σΨ、σΔ" : "沒有 σ", g_data.load_ms);
        if (!d.method.empty()) ImGui::TextDisabled("%s", d.method.c_str());
    }

    float diag_h = ImGui::GetTextLineHeightWithSpacing() * 10.5f;
    ImVec2 avail = ImGui::GetContentRegionAvail();
    float plot_h = avail.y - diag_h;
    if (plot_h < 200) plot_h = 200;
    if (ImPlot::BeginSubplots("##psidelta", 2, 1, ImVec2(-1, plot_h), ImPlotSubplotFlags_LinkAllX)) {
        const char* ylab[2] = {"Ψ (°)", "Δ (°，WVASE 慣例)"};
        const char* ids[2] = {"Ψ##psi", "Δ##delta"};
        for (int k = 0; k < 2; k++) {
            if (g_fit_next) ImPlot::SetNextAxesToFit();
            if (ImPlot::BeginPlot(ids[k], ImVec2(), ImPlotFlags_NoTitle)) {
                ImPlot::SetupAxes("波長 (nm)", ylab[k]);
                if (g_data.ok) {
                    const std::vector<std::vector<double> >& ys = k == 0 ? g_data.psi : g_data.delta;
                    for (size_t j = 0; j < ys.size(); j++)
                        ImPlot::PlotLine(g_data.labels[j].c_str(), g_data.d.wavelength.data(), ys[j].data(),
                                         (int)g_data.d.nw());
                }
                ImPlot::EndPlot();
            }
        }
        ImPlot::EndSubplots();
        if (g_data.ok) g_fit_next = false;
    }

    ImGui::SeparatorText("診斷資訊（XP 實機測試時請拍照或存檔帶回來）");
    ImGui::Text("系統：%s", g_diag.windows.c_str());
    ImGui::Text("顯示卡：%s（驅動 %s）", g_diag.adapter.c_str(), g_diag.driver.c_str());
    ImGui::Text("Direct3D 9：%s", g_diag.caps.c_str());
    ImGui::Text("字型：%s", g_diag.font.c_str());
    ImGui::Text("字型測試：橢圓偏光儀 Ψ Δ λ ε₁ ε₂ ° µm Å ±，繁體「臺灣」「薄膜」「擬合」");
    ImGui::Text("記憶體：%s；畫面 %.0f FPS", memory_line().c_str(), ImGui::GetIO().Framerate);
    if (ImGui::Button("把診斷資訊存成 txt（放在 exe 旁邊）")) {
        std::wstring where;
        save_msg = save_diag(where) ? "已存到 " + to_utf8(where) : "存檔失敗：exe 所在資料夾可能不能寫入（例如在光碟或唯讀隨身碟上）";
    }
    if (!save_msg.empty()) {
        ImGui::SameLine();
        ImGui::TextUnformatted(save_msg.c_str());
    }
    ImGui::End();
}

}  // namespace

int WINAPI WinMain(HINSTANCE inst, HINSTANCE, LPSTR, int show) {
    // 視窗
    WNDCLASSEXW wc;
    ZeroMemory(&wc, sizeof wc);
    wc.cbSize = sizeof wc;
    wc.style = CS_CLASSDC;
    wc.lpfnWndProc = wnd_proc;
    wc.hInstance = inst;
    wc.hIcon = LoadIconW(inst, MAKEINTRESOURCEW(IDI_APP));
    wc.hCursor = LoadCursorW(nullptr, (LPCWSTR)IDC_ARROW);
    wc.lpszClassName = L"ellipsofit_xp";
    RegisterClassExW(&wc);
    HWND hwnd = CreateWindowW(wc.lpszClassName, L"ellipsofit XP \x6E2C\x8A66\x7248",  // 測試版
                              WS_OVERLAPPEDWINDOW, CW_USEDEFAULT, CW_USEDEFAULT, 1100, 760, nullptr, nullptr, inst,
                              nullptr);
    std::string err;
    if (!create_device(hwnd, err)) {
        cleanup_device();
        std::wstring w(err.size() + 1, L'\0');
        int n = MultiByteToWideChar(CP_UTF8, 0, err.c_str(), -1, &w[0], (int)w.size());
        w.resize(n > 0 ? n - 1 : 0);
        MessageBoxW(hwnd, w.c_str(), L"ellipsofit XP", MB_ICONERROR);
        DestroyWindow(hwnd);
        UnregisterClassW(wc.lpszClassName, inst);
        return 1;
    }
    DragAcceptFiles(hwnd, TRUE);
    ShowWindow(hwnd, show);
    UpdateWindow(hwnd);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImPlot::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;   // 不在 exe 旁邊寫 imgui.ini
    io.LogFilename = nullptr;
    ImGui::StyleColorsLight();
    ImPlot::StyleColorsLight();
    ImGui::GetStyle().FrameRounding = 3.0f;

    // 內嵌字型（資源 RCDATA）；資料屬於 exe，不讓 ImGui 釋放
    bool font_ok = false;
    size_t font_bytes = 0;
    if (HRSRC r = FindResourceW(inst, MAKEINTRESOURCEW(IDR_FONT_TC), (LPCWSTR)RT_RCDATA)) {
        if (HGLOBAL h = LoadResource(inst, r)) {
            void* p = LockResource(h);
            font_bytes = SizeofResource(inst, r);
            if (p && font_bytes) {
                ImFontConfig cfg;
                cfg.FontDataOwnedByAtlas = false;
                font_ok = io.Fonts->AddFontFromMemoryTTF(p, (int)font_bytes, 18.0f, &cfg) != nullptr;
            }
        }
    }
    if (!font_ok) io.Fonts->AddFontDefault();

    ImGui_ImplWin32_Init(hwnd);
    ImGui_ImplDX9_Init(g_dev);
    fill_static_diag(font_ok, font_bytes);

    // 命令列帶檔名（拖到 exe 圖示上）
    int argc = 0;
    if (LPWSTR* argv = CommandLineToArgvW(GetCommandLineW(), &argc)) {
        if (argc >= 2) load_file(argv[1]);
        LocalFree(argv);
    }

    bool done = false;
    while (!done) {
        MSG msg;
        while (PeekMessageW(&msg, nullptr, 0U, 0U, PM_REMOVE)) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
            if (msg.message == WM_QUIT) done = true;
        }
        if (done) break;
        if (!g_dropped.empty()) {
            std::wstring p = g_dropped;
            g_dropped.clear();
            load_file(p);
        }
        if (g_device_lost) {
            HRESULT hr = g_dev->TestCooperativeLevel();
            if (hr == D3DERR_DEVICELOST) { Sleep(10); continue; }
            if (hr == D3DERR_DEVICENOTRESET) reset_device();
            g_device_lost = false;
        }
        if (g_resize_w != 0 && g_resize_h != 0) {
            g_pp.BackBufferWidth = g_resize_w;
            g_pp.BackBufferHeight = g_resize_h;
            g_resize_w = g_resize_h = 0;
            reset_device();
        }
        if (IsIconic(hwnd)) { Sleep(50); continue; }

        ImGui_ImplDX9_NewFrame();
        ImGui_ImplWin32_NewFrame();
        ImGui::NewFrame();
        draw_ui(hwnd);
        ImGui::EndFrame();

        g_dev->SetRenderState(D3DRS_ZENABLE, FALSE);
        g_dev->SetRenderState(D3DRS_ALPHABLENDENABLE, FALSE);
        g_dev->SetRenderState(D3DRS_SCISSORTESTENABLE, FALSE);
        g_dev->Clear(0, nullptr, D3DCLEAR_TARGET, D3DCOLOR_RGBA(240, 240, 240, 255), 1.0f, 0);
        if (g_dev->BeginScene() >= 0) {
            ImGui::Render();
            ImGui_ImplDX9_RenderDrawData(ImGui::GetDrawData());
            g_dev->EndScene();
        }
        HRESULT hr = g_dev->Present(nullptr, nullptr, nullptr, nullptr);
        if (hr == D3DERR_DEVICELOST) g_device_lost = true;
    }

    ImGui_ImplDX9_Shutdown();
    ImGui_ImplWin32_Shutdown();
    ImPlot::DestroyContext();
    ImGui::DestroyContext();
    cleanup_device();
    DestroyWindow(hwnd);
    UnregisterClassW(wc.lpszClassName, inst);
    return 0;
}
