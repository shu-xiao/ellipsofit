"""產生 UX 測試用的輸入檔（只用公開範例 webapp/demo_R.dat，不含任何真實量測資料）。

用法：python tests/ux/make_inputs.py OUT_DIR
產生：
  S1_psi_70.dat / S1_del_70.dat  Ψ、Δ 分開、沒有 header 的兩欄檔（檔名決定種類）
  S1_70.dat                       沒有 header、檔名看不出種類的兩欄檔（應被拒絕並給提示）
  bad.dat                         完全不是資料的檔（應顯示讀檔錯誤）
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
(out / 'bad.dat').write_text('hello world\nthis is not data\n')
print(f'{len(rows)} 點，寫到 {out}')
