"""WVASE 3.856 匯出的反射 .dat（只有一個入射角）與 pT 穿透檔，在各種存檔方式下都要讀得懂

使用者回報：WVASE 3.856 / HardVer 6.256 匯出的 .dat（檔頭一行 `R`、`VASEmethod[...]`、`Original[r.dat]`、
`nm`，資料每行 波長 AOI Ψ Δ σΨ σΔ，分隔有 tab 也有單一空白）網頁版認不出 Ψ、Δ。
這裡的檔案只「照那個版面」重建，數值全取自公開範例 webapp/demo_R.dat（模擬資料），不含任何真實量測。

涵蓋：
- 編碼：UTF-8、UTF-8 BOM、UTF-16（BOM）、UTF-16 LE / BE 沒有 BOM；換行 CRLF、LF、只有 CR
  （舊版 UTF-16 一律當 UTF-8 讀，字元間夾 \\x00，VASEmethod[ 認不出來，報「寬格式 header 找不到 Psi_xx 欄」）
- Python io.read_reflection 與網頁 core.js（normalizeTextBytes → parseReflection / classifyDataFile）結果一致
- 網頁一次選了好幾個檔、其中有完整的 Ψ/Δ 檔時，不再整批報「看不出是 Ψ 還是 Δ」
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ellipsometry.core.io import _sniff_encoding, read_reflection  # noqa: E402

HEADER = [
    'R',
    'VASEmethod[EllipsometerType=0, Isotropic, AutoRetarder=0, TrackPol=1, Pol>=0, Revs=10.0, '
    'MaxRevs=100.0, I_Threshold=0.40, I_MinUsable=0.005,',
    ' AutoSlit=1700, WVASE=3.856, HardVer=6.256, Tue Dec 29 11:54:19 2026]',
    'Original[r.dat]',
    'nm',
]


def _demo_rows(aoi=65.0):
    rows = []
    for line in (ROOT / 'webapp' / 'demo_R.dat').read_text(encoding='utf-8').splitlines():
        p = line.split()
        if len(p) >= 6:
            try:
                v = [float(x) for x in p[:6]]
            except ValueError:
                continue
            if abs(v[1] - aoi) < 1e-9:
                rows.append(v)
    assert len(rows) > 20
    return rows


def _text(newline='\r\n'):
    """WVASE 3.856 版面；每 5 行有一行最後兩欄只隔一個空白（和使用者的檔一樣）"""
    out = list(HEADER)
    for i, v in enumerate(_demo_rows()):
        s = [f'{v[0]:.6f}', f'{v[1]:.6f}', f'{v[2]:.6f}', f'{v[3]:.5f}', f'{v[4]:.6g}', f'{v[5]:.6g}']
        out.append('\t'.join(s[:5]) + ' ' + s[5] if i % 5 == 3 else '\t'.join(s))
    return newline.join(out) + newline


VARIANTS = {
    'utf8_crlf': lambda: _text().encode('utf-8'),
    'utf8_lf': lambda: _text('\n').encode('utf-8'),
    'utf8_cr_only': lambda: _text('\r').encode('utf-8'),
    'utf8_bom': lambda: _text().encode('utf-8-sig'),
    'utf16_bom': lambda: _text().encode('utf-16'),
    'utf16le_nobom': lambda: _text().encode('utf-16-le'),
    'utf16be_bom': lambda: b'\xfe\xff' + _text().encode('utf-16-be'),
    'utf16be_nobom': lambda: _text().encode('utf-16-be'),
}


def _expected():
    a = np.array(_demo_rows())
    return a[:, 0], a[:, 2], a[:, 3], a[:, 4], a[:, 5]


@pytest.mark.parametrize('name', sorted(VARIANTS))
def test_python_reads_wvase_3856_single_aoi(tmp_path, name):
    f = tmp_path / f'SE_sample_{name}.dat'
    f.write_bytes(VARIANTS[name]())
    d = read_reflection(f)
    wl, psi, dl, sp, sd = _expected()
    assert d.angles == [65.0]
    np.testing.assert_allclose(d.wavelength, wl)
    np.testing.assert_allclose(d.psi[:, 0], psi, atol=1e-6)
    # 讀檔時 Δ_tmm = 180° − Δ_WVASE（包到 ±180°）
    np.testing.assert_allclose(d.delta[:, 0], (180.0 - dl + 180) % 360 - 180, atol=1e-5)
    np.testing.assert_allclose(d.sigma_psi[:, 0], sp, rtol=1e-5)
    np.testing.assert_allclose(d.sigma_delta[:, 0], sd, rtol=1e-5)
    assert d.x_unit == 'nm'


def test_sniff_encoding(tmp_path):
    exp = {'utf8_crlf': 'utf-8', 'utf8_bom': 'utf-8-sig', 'utf16_bom': 'utf-16',
           'utf16le_nobom': 'utf-16-le', 'utf16be_nobom': 'utf-16-be', 'utf16be_bom': 'utf-16'}
    for k, enc in exp.items():
        f = tmp_path / f'{k}.dat'
        f.write_bytes(VARIANTS[k]())
        assert _sniff_encoding(f) == enc, k
    # 純數字 ASCII、空檔、很短的檔不誤判
    for raw in (b'', b'1', b'300 0.5\n', b'\x00'):
        f = tmp_path / 'short.dat'
        f.write_bytes(raw)
        assert _sniff_encoding(f) == 'utf-8'


NODE = r"""
const fs = require('fs');
global.self = global;
// 只載入本 repo 自己的 webapp/core.js（瀏覽器 classic script，掛在 self 上），和 test_js_core.py 同樣做法
eval(fs.readFileSync(process.argv[2], 'utf8'));
const out = {};
for (const [k, b64] of Object.entries(JSON.parse(fs.readFileSync(process.argv[3], 'utf8')))) {
  const b = Buffer.from(b64, 'base64');
  const buf = b.buffer.slice(b.byteOffset, b.byteOffset + b.length);
  const norm = EFCore.normalizeTextBytes(buf);
  const t = new TextDecoder().decode(norm);
  const d = EFCore.parseReflection(t);
  out[k] = {kind: EFCore.classifyDataFile('SE_sample.dat', t.slice(0, 4096)), wvase: EFCore.wvaseKind(t),
            same: norm === buf, wl: d.wavelength, ang: d.angles,
            psi: d.psi.map((r) => r[0]), delta: d.delta.map((r) => r[0]),
            sp: d.sigma_psi.map((r) => r[0]), sd: d.sigma_delta.map((r) => r[0])};
}
// 圖片之類的二進位檔不經過這裡（只有 R/T 資料欄呼叫），但純 ASCII／UTF-8 一定原樣傳回
const ascii = new TextEncoder().encode('300\t0.5\n').buffer;
out._ascii_same = EFCore.normalizeTextBytes(ascii) === ascii;
fs.writeFileSync(process.argv[4], JSON.stringify(out));
"""


@pytest.mark.skipif(shutil.which('node') is None, reason='需要 node')
def test_js_core_reads_same_as_python(tmp_path):
    import base64
    inp = {k: base64.b64encode(fn()).decode() for k, fn in VARIANTS.items()}
    (tmp_path / 'in.json').write_text(json.dumps(inp), encoding='utf-8')
    (tmp_path / 'run.js').write_text(NODE, encoding='utf-8')
    subprocess.run(['node', str(tmp_path / 'run.js'), str(ROOT / 'webapp' / 'core.js'),
                    str(tmp_path / 'in.json'), str(tmp_path / 'out.json')], check=True, timeout=60)
    out = json.loads((tmp_path / 'out.json').read_text(encoding='utf-8'))
    assert out.pop('_ascii_same') is True
    wl, psi, dl, sp, sd = _expected()
    for k, r in out.items():
        assert r['kind'] == 'R' and r['wvase'] == 'R', k
        assert r['ang'] == [65], k
        np.testing.assert_allclose(r['wl'], wl, err_msg=k)
        np.testing.assert_allclose(r['psi'], psi, atol=1e-6, err_msg=k)
        np.testing.assert_allclose(r['delta'], (180.0 - dl + 180) % 360 - 180, atol=1e-5, err_msg=k)
        np.testing.assert_allclose(r['sp'], sp, rtol=1e-5, err_msg=k)
        np.testing.assert_allclose(r['sd'], sd, rtol=1e-5, err_msg=k)
    # UTF-8（CRLF / LF / BOM）原樣傳回不複製；UTF-16 和只有 CR 的才轉
    assert out['utf8_crlf']['same'] and out['utf8_lf']['same'] and out['utf8_bom']['same']
    assert not out['utf16_bom']['same'] and not out['utf8_cr_only']['same']


def test_index_html_multi_select_loads_whole_file():
    """一起選好幾個檔、其中有完整的 Ψ/Δ 檔：載入那個檔並跳通知，不再整批報「看不出是 Ψ 還是 Δ」"""
    html = (ROOT / 'webapp' / 'index.html').read_text(encoding='utf-8')
    fr = html[html.index("$('fR').onchange"):html.index("$('splitApply').onclick")]
    assert 'EFCore.normalizeTextBytes(f.bytes)' in fr
    assert 'SPLIT_HEADER_HINT' not in fr   # 舊版整批錯誤訊息
    assert "notify('multiR'" in fr
    assert 'EFCore.wvaseKind(' in fr
    ft = html[html.index("$('fT').onchange"):]
    ft = ft[:ft.index('\n};')]
    assert 'EFCore.normalizeTextBytes(f.bytes)' in ft


# ---------------------------------------------------------------------------
# 穿透：WVASE 3.856 的 pT 檔（檔頭 t、RTmethod[...]、每行 pT 波長 AOI T σT，有幾行最後兩欄只隔一個空白）
# 數值是合成的，不是任何真實量測。pT/sT/uT 一律是 0–1 分數，不會自動除以 100
# ---------------------------------------------------------------------------

def _t_rows():
    wl = np.arange(300.0, 1010.0, 10.0)
    T = 0.30 + 0.05 * np.sin(wl / 80.0)
    return wl, np.round(T, 6), np.round(0.0266 * T, 8)


def _t_text(newline='\r\n'):
    out = ['t', 'RTmethod[PolRT=-0.00, RevsRT=10.0, SlitRT=1700, AutoSlitMin=100, Interleave=Off, '
                'WVASE=3.856, HardVer=6.256, synthetic]', 'Original[synthetic_t.dat]', 'nm']
    for i, (w, t, s) in enumerate(zip(*_t_rows())):
        v = ['pT', f'{w:.6f}', '0.000000', f'{t:.6g}', f'{s:.6g}']
        out.append('\t'.join(v[:4]) + ' ' + v[4] if i % 9 == 7 else '\t'.join(v))
    return newline.join(out) + newline


T_VARIANTS = {
    'utf8_crlf': lambda: _t_text().encode('utf-8'),
    'utf8_cr_only': lambda: _t_text('\r').encode('utf-8'),
    'utf16_bom': lambda: _t_text().encode('utf-16'),
    'utf16le_nobom': lambda: _t_text().encode('utf-16-le'),
}


@pytest.mark.parametrize('name', sorted(T_VARIANTS))
def test_python_reads_wvase_3856_pT(tmp_path, name):
    from ellipsometry.core.io import read_transmission
    f = tmp_path / f'sample_t_{name}.dat'
    f.write_bytes(T_VARIANTS[name]())
    d = read_transmission(f)
    wl, T, s = _t_rows()
    np.testing.assert_allclose(d.wavelength, wl)
    np.testing.assert_allclose(d.T, T, rtol=1e-5)
    np.testing.assert_allclose(d.sigma_T, s, rtol=1e-5)
    assert d.unit == 'fraction' and d.angle == 0.0 and d.polarization == 'p'


NODE_T = r"""
const fs = require('fs');
global.self = global;
// 只載入本 repo 自己的 webapp/core.js，和 test_js_core.py 同樣做法
eval(fs.readFileSync(process.argv[2], 'utf8'));
const out = {};
for (const [k, b64] of Object.entries(JSON.parse(fs.readFileSync(process.argv[3], 'utf8')))) {
  const b = Buffer.from(b64, 'base64');
  const t = new TextDecoder().decode(EFCore.normalizeTextBytes(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)));
  const d = EFCore.parseTransmission(t);
  out[k] = {kind: EFCore.classifyDataFile('20250213_sample_t.dat', t.slice(0, 4096)), wl: d.wavelength, T: d.T,
            s: d.sigma_T, unit: d.unit, angle: d.angle, pol: d.polarization};
}
fs.writeFileSync(process.argv[4], JSON.stringify(out));
"""


@pytest.mark.skipif(shutil.which('node') is None, reason='需要 node')
def test_js_core_reads_pT_same_as_python(tmp_path):
    import base64
    inp = {k: base64.b64encode(fn()).decode() for k, fn in T_VARIANTS.items()}
    (tmp_path / 'in.json').write_text(json.dumps(inp), encoding='utf-8')
    (tmp_path / 'run.js').write_text(NODE_T, encoding='utf-8')
    subprocess.run(['node', str(tmp_path / 'run.js'), str(ROOT / 'webapp' / 'core.js'),
                    str(tmp_path / 'in.json'), str(tmp_path / 'out.json')], check=True, timeout=60)
    wl, T, s = _t_rows()
    for k, r in json.loads((tmp_path / 'out.json').read_text(encoding='utf-8')).items():
        assert r['kind'] == 'T', k
        assert r['unit'] == 'fraction' and r['angle'] == 0 and r['pol'] == 'p', k
        np.testing.assert_allclose(r['wl'], wl, err_msg=k)
        np.testing.assert_allclose(r['T'], T, rtol=1e-5, err_msg=k)
        np.testing.assert_allclose(r['s'], s, rtol=1e-5, err_msg=k)
