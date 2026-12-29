# ellipsofit XP 版（開發中）

給 Windows XP SP3 32 位元儀器電腦用的原生版本：C++ 核心 + [Dear ImGui](https://github.com/ocornut/imgui) /
[ImPlot](https://github.com/epezent/implot)（Win32 + DirectX 9），靜態連結成單一 exe，XP 上不必安裝任何東西。
那台機器記憶體 1 GB、永久離線、沒有 .NET，Python、Pyodide 網頁版、.NET 都不適合，所以另寫原生版。

**目前是第 1 個里程碑：測試 exe。** 只能開 WVASE Ψ/Δ 反射 `.dat`、畫 Ψ、Δ 對波長、顯示診斷資訊；還不能擬合。
用來確認視窗、DirectX 9、內嵌中文字型、開檔對話框在 XP 實機上正常。實機測試步驟：[XP_TEST.md](XP_TEST.md)。

## 檔案

| 路徑 | 內容 |
|---|---|
| `src/wvase_dat.{h,cpp}` | WVASE Ψ/Δ `.dat` 讀檔，逐條對照 `ellipsometry/core/io.py` 的 `_read_wvase_real`（編碼、單位行、AOI 分組、Δ 慣例） |
| `src/main.cpp` | 視窗、DirectX 9（硬體 → 混合 → 軟體頂點處理依序試）、介面、診斷資訊 |
| `src/xp_stubs.cpp` | 讓 exe 不匯入 XP 沒有的 API：dwmapi 空殼、`efx_timegm`、`GetThreadId` 替代 |
| `src/app.rc` | 圖示、內嵌字型（RCDATA）、版本資訊 |
| `tools/make_font_subset.py` | Noto Sans CJK TC → 子集（ASCII、希臘字母、符號、Big5 全部漢字，約 1.4 萬字、3.5 MB） |
| `tools/check_xp_imports.py` | 匯入表檢查：PE 標頭版本、DLL 白名單、每個函式對照 ReactOS 匯出表與 Server 2003 專有清單 |
| `tools/reactos_specs.txt` | 上面用到的 ReactOS `.spec`（固定 commit + sha256） |
| `tests/parse_dump.cpp` | 在 Linux 上把讀檔結果印成 JSON；`tests/test_xp_native_parser.py` 用它和 Python 逐點比對 |

## 建置

```bash
# Ubuntu 24.04
sudo apt-get install g++-mingw-w64-i686-win32 binutils-mingw-w64-i686 python3-fonttools fonts-noto-cjk
bash xp/build.sh          # → xp/build/ellipsofit-xp.exe、xp/build/dist/ellipsofit-xp-<版本>.zip
```

`build.sh` 會下載固定版本的 Dear ImGui 1.93.1、ImPlot 1.1（sha256 檢查）和 ReactOS 匯出表，最後跑匯入表檢查。
CI：`.github/workflows/xp.yml`，產出的 zip 在 Actions 的 artifact；另外用 Wine 開一次截圖，只當參考。

### 為什麼要這些編譯選項

XP 上只要匯入表裡有一個它沒有的函式，程式就整支開不起來。實測（mingw-w64 GCC 13）會帶進 Vista 以後 API 的來源與處理：

| 來源 | 會匯入的 API | 處理 |
|---|---|---|
| posix 執行緒模型（winpthreads） | `GetTickCount64` | 用 win32 執行緒模型（`g++-mingw-w64-i686-win32`） |
| `<iostream>`／`<sstream>`／`<fstream>`、`std::thread` | 條件變數 | 不用這些標頭 |
| 函式內 `static` 變數的執行緒鎖 | `InitializeConditionVariable` 等 | `-fno-threadsafe-statics`（程式只有一條執行緒） |
| libgcc `gthr-win32.o`（例外處理的 mutex） | `GetThreadId` | `xp_stubs.cpp` 提供 `__imp__GetThreadId@4`，執行時才找原生函式，沒有就用 `NtQueryInformationThread` |
| ImPlot 時間軸的 `_mkgmtime` | msvcrt `_mkgmtime32` | `build.sh` 改接到 `efx_timegm` |
| `imgui_impl_win32.cpp` 的 `EnableAlphaCompositing` | `dwmapi.dll` | `xp_stubs.cpp` 給空殼，不連結 dwmapi |

另外 `-D_WIN32_WINNT=0x0501` 讓 Vista 以後的 API 在標頭裡就看不到；連結時把 PE 標頭的 OS／子系統版本標成 5.1。
內嵌字型 Noto Sans CJK TC 沒有下標數字（₁ ₂）和上標負號（⁻），介面文字請寫 ε1、cm-1，否則會顯示成問號（Wine 截圖上看到的）。

匯入表檢查是靜態的，只能保證「每個函式 XP 都有」，行為和驅動程式的問題仍要實機測試。

## 之後的里程碑

1. ~~測試 exe~~（本版）
2. C++ 核心照 `webapp/core.js`：T 檔讀取、材料表、Drude ρ/τ + Lorentz、TMM、WVASE MSE、Marquardt + 精修、±90% 誤差
3. 對照測試：同一份 C++ 在 Linux 編成共享庫或命令列，pytest 和 Python 核心逐點比對
4. 介面：層結構、參數表（值、上下限、是否擬合）、擬合、結果、匯出 ε₁/ε₂、n,k
