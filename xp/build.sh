#!/usr/bin/env bash
# 在 Linux 上用 mingw-w64 交叉編譯 XP 測試版 exe（CI 和本機同一支）。
#
# 需要（Ubuntu）：g++-mingw-w64-i686-win32 binutils-mingw-w64-i686 python3-fonttools fonts-noto-cjk curl
# 產出：xp/build/ellipsofit-xp.exe，並跑 tools/check_xp_imports.py 檢查匯入表。
#
# 為什麼這樣編（REPORT 實測）：win32 執行緒模型 + 不用 iostream／std::thread，exe 才不會匯入
# Vista 以後才有的 API（條件變數、GetTickCount64）；-static 把 libstdc++／libgcc 都包進去，XP 上不必裝任何東西。
set -euo pipefail
cd "$(dirname "$0")"
XP=$(pwd)
B="$XP/build"
DEPS="$B/deps"
mkdir -p "$DEPS"

CXX=${CXX:-i686-w64-mingw32-g++-win32}
WINDRES=${WINDRES:-i686-w64-mingw32-windres}
OBJDUMP=${OBJDUMP:-i686-w64-mingw32-objdump}
NOTO_TTC=${NOTO_TTC:-/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc}
VERSION=${EFX_VERSION:-$(git -C "$XP" rev-parse --short HEAD 2>/dev/null || echo dev)}

# ---- 第三方原始碼（固定版本 + sha256）
fetch() {  # name url sha256
  local tgz="$DEPS/$1.tar.gz"
  if [ ! -f "$tgz" ] || ! echo "$3  $tgz" | sha256sum -c --quiet - >/dev/null 2>&1; then
    curl -fsSL -o "$tgz" "$2"
  fi
  echo "$3  $tgz" | sha256sum -c --quiet - || { echo "$1 的 sha256 不符：$2" >&2; exit 1; }
  rm -rf "$DEPS/$1" && mkdir -p "$DEPS/$1"
  tar -xzf "$tgz" -C "$DEPS/$1" --strip-components=1
}
fetch imgui https://github.com/ocornut/imgui/archive/refs/tags/v1.93.1.tar.gz \
  ab054563b427b32d3096a1bd975813d355aaabecfeb537f13cfda9d1dedfe2af
fetch implot https://github.com/epezent/implot/archive/refs/tags/v1.1.tar.gz \
  f13e1e111db2df1687e1568644429c2184eb5115867dc76bb0a8bd17a2e72ae8

# ReactOS 匯出表（check_xp_imports.py 用來判斷 XP 有沒有某個函式）
ROS_COMMIT=$(sed -n 's/^# commit //p' tools/reactos_specs.txt)
mkdir -p "$DEPS/reactos"
grep -v '^#' tools/reactos_specs.txt | while read -r sum path; do
  f="$DEPS/reactos/$(basename "$path")"
  if ! echo "$sum  $f" | sha256sum -c --quiet - >/dev/null 2>&1; then
    curl -fsSL -o "$f" "https://raw.githubusercontent.com/reactos/reactos/$ROS_COMMIT/$path"
    echo "$sum  $f" | sha256sum -c --quiet - || { echo "ReactOS $path 的 sha256 不符" >&2; exit 1; }
  fi
done

# ImPlot 的時間軸用 _mkgmtime；mingw-w64 會把它接到 msvcrt.dll 的 _mkgmtime32，那是 Vista 版 msvcrt 才有的。
# 這個程式沒有時間軸，改接到 src/xp_stubs.cpp 自己寫的 efx_timegm（純計算，不呼叫任何 DLL）。
n=$(grep -c '_mkgmtime(ptm)' "$DEPS/implot/implot.cpp" || true)
[ "$n" = 1 ] || { echo "implot.cpp 裡 _mkgmtime(ptm) 出現 $n 次（預期 1 次），ImPlot 改版了，請更新這段" >&2; exit 1; }
sed -i 's/_mkgmtime(ptm)/efx_timegm(ptm)/; s/^ImPlotTime MkGmtTime(struct tm \*ptm) {/extern "C" time_t efx_timegm(struct tm*);\n&/' "$DEPS/implot/implot.cpp"
grep -q '^extern "C" time_t efx_timegm' "$DEPS/implot/implot.cpp" || { echo "implot.cpp 改不到 MkGmtTime，請更新這段" >&2; exit 1; }

# ---- 中文字型子集 → 資源
python3 tools/make_font_subset.py "$NOTO_TTC" "$B/font_tc.otf"
cp ../ellipsofit.ico "$B/ellipsofit.ico"
cp src/app.rc src/resource.h "$B/"
(cd "$B" && "$WINDRES" -O coff -i app.rc -o app_res.o)

# ---- 編譯
# _WIN32_WINNT=0x0501（XP）：Vista 以後才有的 API 在標頭裡就看不到，誤用會直接編譯失敗。
# -fno-threadsafe-statics：函式內的 static 變數不加執行緒鎖。GCC 13 的 win32 執行緒模型用 Vista 的
#   條件變數（InitializeConditionVariable 等）實作那個鎖；這個程式只有一條執行緒，不需要。
# -march=pentium4：目標機是 Pentium 4（有 SSE2）；-mfpmath=sse 讓浮點結果和 x86-64 上的測試一致。
CXXFLAGS=(-std=c++17 -O2 -march=pentium4 -mfpmath=sse -ffunction-sections -fdata-sections -fno-threadsafe-statics
  -DWINVER=0x0501 -D_WIN32_WINNT=0x0501 -DPSAPI_VERSION=1 -DIMGUI_DISABLE_OBSOLETE_FUNCTIONS
  "-DEFX_VERSION=\"$VERSION\"" -I"$DEPS/imgui" -I"$DEPS/imgui/backends" -I"$DEPS/implot" -Isrc)
SRCS=(src/main.cpp src/wvase_dat.cpp src/xp_stubs.cpp
  "$DEPS/imgui/imgui.cpp" "$DEPS/imgui/imgui_draw.cpp" "$DEPS/imgui/imgui_tables.cpp" "$DEPS/imgui/imgui_widgets.cpp"
  "$DEPS/imgui/backends/imgui_impl_win32.cpp" "$DEPS/imgui/backends/imgui_impl_dx9.cpp"
  "$DEPS/implot/implot.cpp" "$DEPS/implot/implot_items.cpp")
OBJS=() PIDS=()
mkdir -p "$B/obj"
for s in "${SRCS[@]}"; do
  o="$B/obj/$(basename "${s%.cpp}").o"
  "$CXX" "${CXXFLAGS[@]}" -c "$s" -o "$o" &
  PIDS+=($!) OBJS+=("$o")
done
for p in "${PIDS[@]}"; do wait "$p"; done
# PE 標頭標成 XP（5.1）；-s 去掉符號表
"$CXX" -o "$B/ellipsofit-xp.exe" "${OBJS[@]}" "$B/app_res.o" \
  -static -static-libgcc -static-libstdc++ -mwindows -s -Wl,--gc-sections \
  -Wl,--major-os-version,5,--minor-os-version,1,--major-subsystem-version,5,--minor-subsystem-version,1 \
  -ld3d9 -lgdi32 -limm32 -lcomdlg32 -lshell32 -lpsapi -lole32

ls -l "$B/ellipsofit-xp.exe"
python3 tools/check_xp_imports.py --objdump "$OBJDUMP" "$B/ellipsofit-xp.exe"

# ---- 打包：zip 內一律用 ASCII 檔名（XP 內建的 zip 解壓不認 UTF-8 檔名）；txt 加 UTF-8 BOM 與 CRLF，XP 記事本才看得懂中文
python3 - "$B" "$VERSION" <<'PY'
import pathlib, sys, zipfile
b, ver = pathlib.Path(sys.argv[1]), sys.argv[2]
xp = b.parent
root = xp.parent
def txt(path):
    s = pathlib.Path(path).read_text(encoding='utf-8', errors='replace').replace('\r\n', '\n')
    return ('\ufeff' + s.replace('\n', '\r\n')).encode('utf-8')
files = {
    'ellipsofit-xp.exe': (b / 'ellipsofit-xp.exe').read_bytes(),
    'demo_R.dat': (root / 'webapp' / 'demo_R.dat').read_bytes(),
    'README-XP-TEST.txt': txt(xp / 'XP_TEST.md'),
    'LICENSE-ellipsofit-GPL3.txt': txt(root / 'LICENSE'),
    'LICENSE-DearImGui-MIT.txt': txt(b / 'deps' / 'imgui' / 'LICENSE.txt'),
    'LICENSE-ImPlot-MIT.txt': txt(b / 'deps' / 'implot' / 'LICENSE'),
    'LICENSE-NotoSansCJK-OFL.txt': txt('/usr/share/doc/fonts-noto-cjk/copyright'),
}
dist = b / 'dist'
dist.mkdir(exist_ok=True)
z = dist / f'ellipsofit-xp-{ver}.zip'
with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as f:
    for name, data in files.items():
        f.writestr(f'ellipsofit-xp/{name}', data)
print(f'{z}  {z.stat().st_size / 1e6:.2f} MB')
PY
