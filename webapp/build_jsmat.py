"""
從 pylib.json 產生 JS 計算核心用的材料表 jsmat.json：{名稱: {wl: [...], n: [...], k: [...]}}

    python webapp/build_jsmat.py dist/pylib.json dist/jsmat.json

- 表格材料（csv、表格式 .mat）：直接輸出 Pointwise 的原始資料點，JS 用同一個 PCHIP 內插，結果與 Python 一致
- 解析式材料（GenOsc .mat 等）：在 100–3000 nm、每 1 nm 取樣，JS 再做 PCHIP（與 Python 差 < 1e-6，
  範圍外改為端點常數外推）
用 pylib.json 裡的同一份 Python 原始碼與材料檔計算，確保和瀏覽器裡的 Python 看到的材料相同。
"""
import json
import sys
import tempfile
from pathlib import Path


def table() -> dict:
    """目前 sys.path 上的 ellipsometry 材料庫 → {名稱: {wl, n, k}}（電腦版直接用本機材料庫）"""
    import numpy as np
    from ellipsometry.core.dispersion import MaterialLibrary, Pointwise
    out = {}
    grid = np.arange(100.0, 3000.0 + 0.5, 1.0)
    for name in MaterialLibrary.list_available():
        if name == 'air':
            continue
        try:
            m = MaterialLibrary.get(name)
        except Exception as e:      # Python 也讀不了的材料（例如資料點重複）就略過
            print(f'  skip {name}: {e}')
            continue
        if isinstance(m, Pointwise):
            wl, n, k = m.wl, m.n, m.k
        else:
            nc = m.n_complex(grid)
            wl, n, k = grid, nc.real, nc.imag
        out[name] = {'wl': [float(f'{x:.10g}') for x in wl], 'n': [float(f'{x:.10g}') for x in n],
                     'k': [float(f'{x:.10g}') for x in k]}
    return out


def main(pylib_path, out_path):
    files = json.loads(Path(pylib_path).read_text(encoding='utf-8'))
    with tempfile.TemporaryDirectory() as tmp:
        for rel, txt in files.items():
            p = Path(tmp) / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(txt, encoding='utf-8')
        sys.path.insert(0, tmp)
        try:
            out = table()
        finally:
            if tmp in sys.path:
                sys.path.remove(tmp)
    Path(out_path).write_text(json.dumps(out, separators=(',', ':')), encoding='utf-8')
    print(f'jsmat.json: {len(out)} materials, {Path(out_path).stat().st_size / 1e6:.2f} MB')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
