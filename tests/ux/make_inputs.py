"""產生 UX 測試用的輸入檔（只用公開範例 webapp/demo_R.dat，不含任何真實量測資料）。

用法：python tests/ux/make_inputs.py OUT_DIR
產生：
  S1_psi_70.dat / S1_del_70.dat  Ψ、Δ 分開、沒有 header 的兩欄檔（檔名決定種類）
  S1_70.dat                       沒有 header、檔名看不出種類的兩欄檔（應被拒絕並給提示）
  H_a_70.dat / H_b_70.dat         檔名沒有 psi/del、靠第一行 header 標示 Ψ、Δ（應可讀入）
  bad.dat                         完全不是資料的檔（應顯示讀檔錯誤）
  W_400_1000.dat                  WVASE 格式、只有 400–1000 nm（擬合範圍應跟著資料）
  W_eV.dat                        WVASE 格式、單位行是 eV（應換算成同一組波長）
  W_u16.dat                       WVASE 3.856 樣式（檔頭 R、單一 AOI、tab 與單一空白混用、CRLF），存成 UTF-16（應可讀入）
  W_notes.csv                     和 W_u16.dat 一起選的別的檔（應只載入 W_u16.dat 並跳通知）
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
out = Path(sys.argv[1] if len(sys.argv) > 1 else 'tests/ux/.inputs')
out.mkdir(parents=True, exist_ok=True)

rows = []
for line in (ROOT / 'webapp' / 'demo_R.dat').read_text().splitlines():
    p = line.split()
    if len(p) >= 4:
        try:
            wl, aoi, psi, dl = (float(x) for x in p[:4])
        except ValueError:
            continue
        if abs(aoi - 70) < 1e-6:
            rows.append((wl, psi, dl))
assert rows, 'demo_R.dat 裡找不到 70° 的資料'

(out / 'S1_psi_70.dat').write_text(''.join(f'{w:g}\t{p:.6f}\n' for w, p, _ in rows))
(out / 'S1_del_70.dat').write_text(''.join(f'{w:g}\t{d:.6f}\n' for w, _, d in rows))
(out / 'S1_70.dat').write_text(''.join(f'{w:g}\t{p:.6f}\n' for w, p, _ in rows))
(out / 'H_a_70.dat').write_text('nm\tPsi_70\n' + ''.join(f'{w:g}\t{p:.6f}\n' for w, p, _ in rows))
(out / 'H_b_70.dat').write_text('nm\tDelta_70\n' + ''.join(f'{w:g}\t{d:.6f}\n' for w, _, d in rows))
(out / 'bad.dat').write_text('hello world\nthis is not data\n')
lines = (ROOT / 'webapp' / 'demo_R.dat').read_text().splitlines()
head, body = lines[:4], [l for l in lines[4:] if l.split()]
sub = [l for l in body if 400 <= float(l.split()[0]) <= 1000]
(out / 'W_400_1000.dat').write_text('\n'.join(head + sub) + '\n')
ev = []
for l in body:
    p = l.split(); p[0] = f'{1239.84198 / float(p[0]):.6f}'; ev.append('\t'.join(p))
(out / 'W_eV.dat').write_text('\n'.join(head[:3] + ['eV'] + ev) + '\n')
u16 = ['R', 'VASEmethod[EllipsometerType=0, Isotropic, WVASE=3.856, simulated demo]', 'Original[r.dat]', 'nm']
for i, (w, ps, dl) in enumerate(rows):
    v = [f'{w:.6f}', '70.000000', f'{ps:.6f}', f'{dl:.5f}', '0.020000', '0.050000']
    u16.append('\t'.join(v[:5]) + ' ' + v[5] if i % 7 == 3 else '\t'.join(v))
(out / 'W_u16.dat').write_bytes(('\r\n'.join(u16) + '\r\n').encode('utf-16'))
(out / 'W_notes.csv').write_text('sample,time\nNbN demo,200 s\n')
print(f'{len(rows)} 點，寫到 {out}')
