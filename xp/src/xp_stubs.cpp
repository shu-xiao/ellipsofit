// dwmapi.dll 是 Vista 才有的 DLL。imgui_impl_win32.cpp 的 ImGui_ImplWin32_EnableAlphaCompositing()
// 直接呼叫三個 Dwm 函式，連結時就會把 dwmapi.dll 放進匯入表，XP 上整支程式會因為找不到 DLL 而開不起來。
// 這個程式從不呼叫那個函式（而且它在 XP 上會先檢查版本直接返回），所以在這裡給三個空殼，
// 讓連結器不必去找 dwmapi.lib。空殼一律回 E_NOTIMPL。
#include <windows.h>

struct _DWM_BLURBEHIND;

extern "C" {
HRESULT WINAPI DwmIsCompositionEnabled(BOOL* enabled) {
    if (enabled) *enabled = FALSE;
    return E_NOTIMPL;
}
HRESULT WINAPI DwmGetColorizationColor(DWORD*, BOOL*) { return E_NOTIMPL; }
HRESULT WINAPI DwmEnableBlurBehindWindow(HWND, const _DWM_BLURBEHIND*) { return E_NOTIMPL; }
}

// ImPlot 的 _mkgmtime 換成這個（build.sh 改 implot.cpp）：UTC 的 struct tm → time_t，
// 和 _mkgmtime 一樣會把超出範圍的月、日正規化並回填 tm_wday、tm_yday。只給 ImPlot 的時間軸用，本程式沒有用到時間軸。
#include <time.h>

extern "C" time_t efx_timegm(struct tm* t) {
    long long y = t->tm_year + 1900LL, m = t->tm_mon;
    y += m / 12;
    m %= 12;
    if (m < 0) { m += 12; y -= 1; }
    // Howard Hinnant days_from_civil
    long long yy = m < 2 ? y - 1 : y;
    long long era = (yy >= 0 ? yy : yy - 399) / 400;
    long long yoe = yy - era * 400;
    long long mp = (m + 9) % 12;
    long long doy = (153 * mp + 2) / 5;
    long long doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    long long days = era * 146097 + doe - 719468 + (t->tm_mday - 1);
    long long s = days * 86400LL + t->tm_hour * 3600LL + t->tm_min * 60LL + t->tm_sec;
    time_t r = (time_t)s;
    if ((long long)r != s) return (time_t)-1;
    struct tm* g = gmtime(&r);   // msvcrt.dll 的 gmtime：XP 就有
    if (g) *t = *g;
    return r;
}

// GCC 13 win32 執行緒模型的 libgcc（gthr-win32.o，例外處理的備用記憶體池會用到它的 mutex）
// 在 __gthr_win32_equal 裡呼叫 kernel32!GetThreadId。那是 Vista／Server 2003 才有的函式，
// 只要匯入表裡有它，XP 就會在啟動時報「找不到程序進入點 GetThreadId」。
// 這裡自己提供 __imp__GetThreadId@4（匯入表指標的符號名），連結器就不會從 kernel32 匯入它：
// 執行時有原生 GetThreadId 就用（Vista 以後），沒有就用 XP 也有的 ntdll!NtQueryInformationThread。
// 本程式只有一條執行緒，實際上不會走到這裡。
namespace {
typedef DWORD(WINAPI* GetThreadIdFn)(HANDLE);
struct ThreadBasicInfo {   // THREAD_BASIC_INFORMATION
    LONG ExitStatus;
    PVOID TebBaseAddress;
    struct { HANDLE UniqueProcess; HANDLE UniqueThread; } ClientId;
    ULONG_PTR AffinityMask;
    LONG Priority;
    LONG BasePriority;
};
typedef LONG(WINAPI* NtQueryInformationThreadFn)(HANDLE, int, PVOID, ULONG, PULONG);

DWORD WINAPI efx_GetThreadId(HANDLE h) {
    static GetThreadIdFn native = (GetThreadIdFn)GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "GetThreadId");
    if (native) return native(h);
    static NtQueryInformationThreadFn q =
        (NtQueryInformationThreadFn)GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "NtQueryInformationThread");
    ThreadBasicInfo tbi;
    if (q && q(h, 0 /* ThreadBasicInformation */, &tbi, sizeof tbi, nullptr) >= 0)
        return (DWORD)(ULONG_PTR)tbi.ClientId.UniqueThread;
    SetLastError(ERROR_NOT_SUPPORTED);
    return 0;
}
}  // namespace

extern "C" {
GetThreadIdFn efx_imp_GetThreadId __asm__("__imp__GetThreadId@4") = efx_GetThreadId;
}
