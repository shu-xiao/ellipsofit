"""檢查 exe 能不能在 Windows XP SP3（32 位元）上載入

exe 匯入表裡只要有一個 XP 沒有的 DLL 或函式，XP 會在啟動時直接報「找不到進入點」或
「找不到 DLL」，整支程式開不起來。這支腳本在 CI 上擋掉這種情況：

1. PE 標頭：要是 PE32（32 位元），OS／子系統版本 ≤ 5.1（XP），GUI 子系統。
2. 匯入的 DLL 必須在 XP_DLLS 清單（XP SP3 內建）裡。
3. 每個匯入函式，要出現在 ReactOS 對應的 .spec 匯出表裡，而且沒有標成只在 XP 之後才有
   （-version=0x600+ 是 Vista 以後、-version=0x502 只在 Server 2003）。ReactOS 以 Server 2003（5.2）為基準，
   所以另外用 NOT_IN_XP 擋掉 Server 2003 才有、XP 沒有的函式（依 Microsoft 文件的最低支援版本）。
4. 用序號匯入（沒有名字）的一律擋下，無法確認。

這是靜態檢查，不能取代實機測試：函式存在但行為不同、或驅動程式的問題，只有在 XP 上跑才知道。

用法：python check_xp_imports.py [--objdump i686-w64-mingw32-objdump] [--specs DIR] exe
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

# XP SP3 內建的 DLL（d3d9.dll 是 XP SP2 起內建的 DirectX 9.0c）
XP_DLLS = {'kernel32.dll', 'user32.dll', 'gdi32.dll', 'msvcrt.dll', 'shell32.dll', 'comdlg32.dll',
           'psapi.dll', 'advapi32.dll', 'ole32.dll', 'd3d9.dll'}

# ReactOS .spec 檔名（ReactOS 對應 Server 2003 的匯出表，標了 Vista 以後新增的函式）
SPEC_OF = {d: d.replace('.dll', '.spec') for d in XP_DLLS}

# Server 2003 有、XP（32 位元）沒有的函式：Microsoft 文件寫「最低支援用戶端 Windows Vista、伺服器 Windows Server 2003」
NOT_IN_XP = {
    'kernel32.dll': {'GetThreadId', 'GetProcessIdOfThread', 'FlsAlloc', 'FlsFree', 'FlsGetValue', 'FlsSetValue',
                     'GetCurrentProcessorNumber', 'GetLargePageMinimum', 'SetThreadStackGuarantee',
                     'InterlockedCompareExchange64', 'Wow64DisableWow64FsRedirection',
                     'Wow64RevertWow64FsRedirection', 'Wow64EnableWow64FsRedirection'},
}

XP_VERSION = 0x501


def parse_spec(path):
    """ReactOS .spec → {函式名: 是否 XP 可用}"""
    out = {}
    for line in Path(path).read_text(encoding='utf-8', errors='replace').splitlines():
        line = line.split('#', 1)[0].strip()
        if not line.startswith('@') and not re.match(r'^\d+\s', line):
            continue
        toks = line.split()[1:]
        if not toks:
            continue
        toks = toks[1:]   # 呼叫慣例（stdcall、cdecl、extern、stub…）
        ok = True
        arch_ok = True
        while toks and toks[0].startswith('-'):
            t = toks.pop(0)
            m = re.match(r'-version=(0x[0-9A-Fa-f]+)(\+|-(0x[0-9A-Fa-f]+))?$', t)
            if m:
                lo = int(m.group(1), 16)
                if m.group(2) == '+':
                    ok = XP_VERSION >= lo
                elif m.group(3):
                    ok = lo <= XP_VERSION <= int(m.group(3), 16)
                else:
                    ok = XP_VERSION == lo
            m = re.match(r'-arch=(\S+)', t)
            if m:
                archs = m.group(1).replace('!', '').split(',')
                neg = '!' in m.group(1)
                hit = any(a in ('i386', 'win32', 'x86') for a in archs)
                arch_ok = (not hit) if neg else hit
        if not toks or not arch_ok:
            continue
        name = toks[0].split('(', 1)[0]
        out[name] = out.get(name, False) or ok
    return out


def read_pe(objdump, exe):
    txt = subprocess.run([objdump, '-p', str(exe)], capture_output=True, text=True, check=True).stdout
    hdr = {}
    for key in ('Magic', 'MajorOSystemVersion', 'MinorOSystemVersion', 'MajorSubsystemVersion',
                'MinorSubsystemVersion', 'Subsystem'):
        m = re.search(rf'^{key}\s+(\S+)', txt, re.M)
        hdr[key] = m.group(1) if m else None
    imports = {}
    dll = None
    in_list = False
    for line in txt.splitlines():
        m = re.match(r'\s*DLL Name:\s*(\S+)', line)
        if m:
            dll = m.group(1).lower()
            imports.setdefault(dll, [])
            in_list = False
            continue
        if dll and 'Hint/Ord' in line:
            in_list = True
            continue
        if in_list:
            if not line.strip():
                in_list = False
                dll = None
                continue
            parts = line.split()
            if len(parts) >= 3:
                imports[dll].append(parts[2])
            elif len(parts) == 2:
                imports[dll].append('#ordinal ' + parts[1])
    return hdr, imports


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('exe')
    ap.add_argument('--objdump', default='i686-w64-mingw32-objdump')
    ap.add_argument('--specs', default=str(Path(__file__).resolve().parent.parent / 'build' / 'deps' / 'reactos'))
    a = ap.parse_args()

    hdr, imports = read_pe(a.objdump, a.exe)
    errors = []
    if hdr['Magic'] != '010b':
        errors.append(f'不是 32 位元 PE32（Magic={hdr["Magic"]}）')
    for k in ('OSystem', 'Subsystem'):
        major, minor = int(hdr[f'Major{k}Version']), int(hdr[f'Minor{k}Version'])
        if (major, minor) > (5, 1):
            errors.append(f'PE 標頭 {k} 版本 {major}.{minor} > 5.1，XP 會拒絕執行')
    if hdr['Subsystem'] != '00000002':
        errors.append(f'子系統不是 Windows GUI（{hdr["Subsystem"]}）')

    specs = {}
    total = 0
    for dll, funcs in sorted(imports.items()):
        total += len(funcs)
        print(f'{dll}: {len(funcs)} 個函式')
        print('    ' + ' '.join(sorted(funcs)))
        if dll not in XP_DLLS:
            errors.append(f'{dll} 不是 XP SP3 內建的 DLL')
            continue
        if dll not in specs:
            specs[dll] = parse_spec(Path(a.specs) / SPEC_OF[dll])
        for f in funcs:
            if f.startswith('#ordinal'):
                errors.append(f'{dll} 用序號匯入（{f}），無法確認 XP 有沒有')
            elif f in NOT_IN_XP.get(dll, ()):
                errors.append(f'{dll}!{f}：Server 2003／Vista 才有，XP 沒有')
            elif f not in specs[dll]:
                errors.append(f'{dll}!{f}：ReactOS 匯出表裡沒有，無法確認 XP 有沒有')
            elif not specs[dll][f]:
                errors.append(f'{dll}!{f}：XP 之後才有（ReactOS 標 Vista+ 或只在 2003）')

    print(f'PE：Magic {hdr["Magic"]}，OS {hdr["MajorOSystemVersion"]}.{hdr["MinorOSystemVersion"]}，'
          f'子系統 {hdr["MajorSubsystemVersion"]}.{hdr["MinorSubsystemVersion"]}；'
          f'{len(imports)} 個 DLL、{total} 個匯入函式')
    if errors:
        print('\n✗ XP 相容性檢查失敗：')
        for e in errors:
            print('  - ' + e)
        sys.exit(1)
    print('✓ 匯入表只用到 XP SP3 有的 DLL 與函式')


if __name__ == '__main__':
    main()
