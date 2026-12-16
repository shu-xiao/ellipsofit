/*
 * ellipsofit.exe - Windows 7 SP1+ x64 minimal no-console launcher
 *
 * Launches "<exe_dir>\python\pythonw.exe" "<exe_dir>\webapp\desktop.py" [args...]
 * with working directory locked to <exe_dir>, so desktop shortcuts and paths
 * with spaces or CJK characters always work cleanly.
 *
 * Build (MSVC x64 Native Tools):
 *   cl /nologo /O2 /W4 /DUNICODE /D_UNICODE ellipsofit_launcher.c /Fe:ellipsofit.exe user32.lib /link /SUBSYSTEM:WINDOWS
 *
 * Build (MinGW-w64):
 *   x86_64-w64-mingw32-gcc -O2 -Wall -municode -mwindows ellipsofit_launcher.c -o ellipsofit.exe -luser32
 */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <wchar.h>

static void show_error(const wchar_t *msg) {
    MessageBoxW(NULL, msg, L"ellipsofit", MB_OK | MB_ICONERROR);
}

int WINAPI wWinMain(HINSTANCE hInst, HINSTANCE hPrev, LPWSTR lpCmdLine, int nShowCmd) {
    (void)hInst;
    (void)hPrev;
    (void)nShowCmd;

    wchar_t exe_path[MAX_PATH];
    DWORD len = GetModuleFileNameW(NULL, exe_path, MAX_PATH);
    if (len == 0 || len >= MAX_PATH) {
        show_error(L"無法取得執行檔路徑。");
        return 1;
    }

    /* Strip filename to obtain <exe_dir> */
    wchar_t *last_sep = NULL;
    for (wchar_t *p = exe_path; *p; ++p) {
        if (*p == L'\\' || *p == L'/') {
            last_sep = p;
        }
    }
    if (!last_sep) {
        show_error(L"無法解析安裝目錄。");
        return 1;
    }
    *last_sep = L'\0';

    wchar_t pythonw[MAX_PATH];
    int n_py = _snwprintf(pythonw, MAX_PATH, L"%ls\\python\\pythonw.exe", exe_path);
    pythonw[MAX_PATH - 1] = L'\0';
    if (n_py < 0 || n_py >= MAX_PATH ||
        GetFileAttributesW(pythonw) == INVALID_FILE_ATTRIBUTES) {
        show_error(L"找不到 python\\pythonw.exe（或安裝路徑過長），請確認獨立安裝包完整解壓。");
        return 1;
    }

    wchar_t script[MAX_PATH];
    int n_sc = _snwprintf(script, MAX_PATH, L"%ls\\webapp\\desktop.py", exe_path);
    script[MAX_PATH - 1] = L'\0';
    if (n_sc < 0 || n_sc >= MAX_PATH ||
        GetFileAttributesW(script) == INVALID_FILE_ATTRIBUTES) {
        show_error(L"找不到 webapp\\desktop.py（或安裝路徑過長），請確認安裝目錄完整。");
        return 1;
    }

    /* Build command line: "<pythonw>" "<script>" [extra args] */
    size_t extra_len = lpCmdLine ? lstrlenW(lpCmdLine) : 0;
    size_t cmd_cap = (size_t)lstrlenW(pythonw) + (size_t)lstrlenW(script) + extra_len + 16;
    wchar_t *cmd = (wchar_t *)HeapAlloc(GetProcessHeap(), HEAP_ZERO_MEMORY, cmd_cap * sizeof(wchar_t));
    if (!cmd) {
        show_error(L"記憶體不足。");
        return 1;
    }

    lstrcpyW(cmd, L"\"");
    lstrcatW(cmd, pythonw);
    lstrcatW(cmd, L"\" \"");
    lstrcatW(cmd, script);
    lstrcatW(cmd, L"\"");
    if (extra_len > 0) {
        lstrcatW(cmd, L" ");
        lstrcatW(cmd, lpCmdLine);
    }

    STARTUPINFOW si;
    PROCESS_INFORMATION pi;
    ZeroMemory(&si, sizeof(si));
    ZeroMemory(&pi, sizeof(pi));
    si.cb = sizeof(si);

    BOOL ok = CreateProcessW(
        pythonw,
        cmd,
        NULL,
        NULL,
        FALSE,
        CREATE_NO_WINDOW,
        NULL,
        exe_path,   /* Lock working directory to <exe_dir> */
        &si,
        &pi
    );

    HeapFree(GetProcessHeap(), 0, cmd);

    if (!ok) {
        show_error(L"啟動 pythonw.exe 失敗；若為 Windows 7，請確認已安裝 Visual C++ 2015-2019 Redistributable (x64)。");
        return 1;
    }

    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return 0;
}