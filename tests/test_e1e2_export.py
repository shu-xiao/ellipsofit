"""匯出薄膜 ε1、ε2（e1e2 .txt）

格式：沒有表頭，每行「波長 nm <tab> ε1 <tab> ε2」，CRLF 換行（最後一行也有），
波長 %g、ε1/ε2 五位有效數字（%.5g）。預設 300–2000 nm、每 10 nm，171 行。
網頁（webapp/index.html 的 fmtG / e1e2Text）和 Python（io.format_e1e2）要逐位元組相同。
"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ellipsometry.core import io  # noqa: E402
from ellipsometry.core.dispersion import create_dispersion  # noqa: E402

LINE = re.compile(r'^-?\d+(\.\d+)?\t-?\d+(\.\d+)?(e[+-]\d\d)?\t-?\d+(\.\d+)?(e[+-]\d\d)?$')

# Drude + 兩個 Lorentz（和 test_js_core 同一組，金屬膜）
SPEC = {'model': 'gen_osc', 'layer': {'e1_offset': 2.0, 'egap': 0, 'poles': {'uv': {'position': 20.0, 'magnitude': 30.0}}},
        'oscillators': [{'type': 'drude', 'amp': 20.0, 'br': 0.3},
                        {'type': 'lorentz', 'amp': 3.0, 'en': 2.5, 'br': 1.5},
                        {'type': 'lorentz', 'amp': 3.0, 'en': 6.0, 'br': 3.0}]}


def test_grid_default():
    wl = io.e1e2_grid()
    assert len(wl) == 171 and wl[0] == 300 and wl[-1] == 2000
    assert np.all(np.diff(wl) == 10)
    assert list(io.e1e2_grid(300, 301, 0.1))[:3] == [300.0, 300.1, 300.2]
    for bad in [(300, 2000, 0), (2000, 300, 10), (0, 2000, 10)]:
        with pytest.raises(ValueError):
            io.e1e2_grid(*bad)


def test_write_format(tmp_path):
    p = tmp_path / 'e1e2_film.txt'
    text = io.write_e1e2(p, SPEC)
    raw = p.read_bytes()
    assert raw == text.encode('ascii')
    assert raw.endswith(b'\r\n') and b'\r\n\r\n' not in raw
    lines = raw.decode().split('\r\n')[:-1]
    assert len(lines) == 171
    assert all(LINE.match(ln) for ln in lines), [ln for ln in lines if not LINE.match(ln)][:3]
    assert lines[0].startswith('300\t') and lines[-1].startswith('2000\t')
    # 五位有效數字：讀回來和直接算的相對誤差 ≤ 5e-5
    w, e1, e2 = io.read_e1e2(p)
    r1, r2 = io.e1e2_of_material(create_dispersion(SPEC), w)
    assert np.allclose(e1, r1, rtol=5e-5, atol=0) and np.allclose(e2, r2, rtol=5e-5, atol=0)
    # 金屬膜：長波長 ε1 < 0
    assert e1[-1] < 0 < e2[-1]


def test_format_matches_printf():
    assert io.format_e1e2([300, 310], [1.58390001, -0.16290], [7.21, 0.068405]) == \
        '300\t1.5839\t7.21\r\n310\t-0.1629\t0.068405\r\n'
    assert io.format_e1e2([1500.5], [123456.7], [0.000012345]) == '1500.5\t1.2346e+05\t1.2345e-05\r\n'


def test_read_e1e2_with_header(tmp_path):
    p = tmp_path / 'x.txt'
    p.write_text('comment\nnm\ne1e2\n300\t1\t2\n310\t3\t4\n')
    w, a, b = io.read_e1e2(p)
    assert list(w) == [300, 310] and list(a) == [1, 3] and list(b) == [2, 4]


# --------------------------------------------------------------------------
# 網頁的格式化（index.html 的 fmtG / e1e2Text）和 Python 一樣
# --------------------------------------------------------------------------
def _page_js():
    h = (ROOT / 'webapp' / 'index.html').read_text(encoding='utf-8')
    a, b = h.index('function fmtG('), h.index('async function e1e2Export(')
    return h[a:b]


@pytest.mark.skipif(shutil.which('node') is None, reason='需要 node')
def test_js_format_matches_python(tmp_path):
    rng = np.random.default_rng(0)
    vals = np.concatenate([
        rng.normal(0, 1, 300) * 10.0 ** rng.integers(-7, 8, 300),
        [0.0, 1.0, -1.0, 7.21, 0.068405, 99999.5, 99999.4, 100000.0, 0.0001, 0.00009999, 1e-5, 123456.7,
         -0.1629, 2.5, 0.5, 1.23455, 9.99995, -24.859, 77.436],
    ]).tolist()
    wl = io.e1e2_grid(300, 2000, 10).tolist() + [300.5, 1234.567, 0.1, 12345678.0]
    n = min(len(vals), len(wl))
    inp = {'wl': wl[:n], 'e1': vals[:n], 'e2': vals[::-1][:n]}
    (tmp_path / 'in.json').write_text(json.dumps(inp))
    runner = _page_js() + r"""
const fs = require('fs');
const inp = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
fs.writeFileSync(process.argv[3], e1e2Text(inp.wl, inp.e1, inp.e2));
"""
    (tmp_path / 'r.js').write_text(runner, encoding='utf-8')
    subprocess.run(['node', str(tmp_path / 'r.js'), str(tmp_path / 'in.json'), str(tmp_path / 'out.txt')], check=True)
    js = (tmp_path / 'out.txt').read_bytes().decode()
    py = io.format_e1e2(inp['wl'], inp['e1'], inp['e2'])
    diff = [(a, b) for a, b in zip(js.split('\r\n'), py.split('\r\n')) if a != b]
    assert not diff, diff[:5]
    assert js == py


@pytest.mark.skipif(shutil.which('node') is None, reason='需要 node')
def test_js_e1e2_file_matches_python(tmp_path):
    """網頁用 core.js 算 n,k 再格式化，結果和 Python write_e1e2 一樣"""
    (tmp_path / 'in.json').write_text(json.dumps({'spec': SPEC}))
    runner = r"""
const fs = require('fs');
global.self = global;
// 載入本 repo 自己的 webapp/core.js（瀏覽器 classic script，掛在 self 上），和 test_js_core 相同
eval(fs.readFileSync(process.argv[2], 'utf8'));
""" + _page_js() + r"""
const inp = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const wl = []; for (let i = 0; i <= 170; i++) wl.push(300 + 10 * i);
const z = EFCore.nComplex(inp.spec, wl);
const e1 = z.map(c => c.re * c.re - c.im * c.im), e2 = z.map(c => 2 * c.re * c.im);
fs.writeFileSync(process.argv[4], e1e2Text(wl, e1, e2));
"""
    (tmp_path / 'r.js').write_text(runner, encoding='utf-8')
    subprocess.run(['node', str(tmp_path / 'r.js'), str(ROOT / 'webapp' / 'core.js'), str(tmp_path / 'in.json'),
                    str(tmp_path / 'out.txt')], check=True)
    js = (tmp_path / 'out.txt').read_bytes().decode()
    py = io.write_e1e2(tmp_path / 'py.txt', SPEC)
    jl, pl = js.split('\r\n'), py.split('\r\n')
    assert len(jl) == len(pl) == 172
    # 浮點最後一位可能不同；數值要一致，文字至少 169/171 行完全相同
    a = np.array([[float(x) for x in ln.split('\t')] for ln in jl[:-1]])
    b = np.array([[float(x) for x in ln.split('\t')] for ln in pl[:-1]])
    assert np.allclose(a, b, rtol=2e-5, atol=0)
    assert sum(x != y for x, y in zip(jl, pl)) <= 2
