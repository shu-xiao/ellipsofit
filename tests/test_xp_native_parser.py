"""XP 版（xp/，C++）的 WVASE Ψ/Δ .dat 讀檔要和 Python io.read_reflection 逐點一致

xp/src/wvase_dat.cpp 用本機 g++ 編成 xp/tests/parse_dump（印 JSON），
再對同一批檔案和 Python 結果比對。沒有 g++ 的環境整個跳過。
檔案全是合成或取自公開範例 webapp/demo_R.dat，不含任何真實量測。
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ellipsometry.core.io import read_reflection  # noqa: E402

CXX = shutil.which('g++') or shutil.which('c++')
pytestmark = pytest.mark.skipif(CXX is None, reason='沒有 C++ 編譯器')

HEADER = [
    'R',
    'VASEmethod[EllipsometerType=0, Isotropic, AutoRetarder=0, TrackPol=1, Pol>=0, Revs=10.0, '
    'MaxRevs=100.0, I_Threshold=0.40, I_MinUsable=0.005,',
    ' AutoSlit=1700, WVASE=3.856, HardVer=6.256, Tue Dec 29 11:54:19 2026]',
    'Original[r.dat]',
]


@pytest.fixture(scope='module')
def dump(tmp_path_factory):
    exe = tmp_path_factory.mktemp('xp') / ('parse_dump.exe' if os.name == 'nt' else 'parse_dump')
    subprocess.run([CXX, '-std=c++11', '-O2', '-Wall', '-Werror', '-o', str(exe),
                    str(ROOT / 'xp' / 'tests' / 'parse_dump.cpp'), str(ROOT / 'xp' / 'src' / 'wvase_dat.cpp')],
                   check=True)

    def run(path):
        p = subprocess.run([str(exe), str(path)], capture_output=True)
        out = json.loads(p.stdout.decode('utf-8'))
        assert (p.returncode == 0) == ('error' not in out), out
        return out
    return run


def _demo_rows():
    rows = []
    for line in (ROOT / 'webapp' / 'demo_R.dat').read_text(encoding='utf-8').splitlines():
        p = line.split()
        if len(p) >= 6:
            try:
                rows.append([float(x) for x in p[:6]])
            except ValueError:
                pass
    assert len(rows) > 100
    return rows


def _text(rows, unit_line='nm', newline='\r\n', tag=''):
    out = HEADER + ([unit_line] if unit_line else [])
    for i, v in enumerate(rows):
        s = [f'{v[0]:.6f}', f'{v[1]:.6f}', f'{v[2]:.6f}', f'{v[3]:.5f}', f'{v[4]:.6g}', f'{v[5]:.6g}']
        line = '\t'.join(s[:5]) + ' ' + s[5] if i % 5 == 3 else '\t'.join(s)
        out.append(tag + line)
    return newline.join(out) + newline


def _compare(c, py):
    n_a = len(py.angles)
    assert c['angles'] == pytest.approx(list(py.angles), abs=0)
    np.testing.assert_allclose(c['wavelength'], py.wavelength, rtol=1e-13, atol=0)
    np.testing.assert_allclose(np.reshape(c['psi'], (-1, n_a)), py.psi, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.reshape(c['delta_tmm'], (-1, n_a)), py.delta, rtol=0, atol=1e-9)
    assert c['has_sigma'] == (py.sigma_psi is not None)
    if py.sigma_psi is not None:
        np.testing.assert_allclose(np.reshape(c['sigma_psi'], (-1, n_a)), py.sigma_psi, atol=0)
        np.testing.assert_allclose(np.reshape(c['sigma_delta'], (-1, n_a)), py.sigma_delta, atol=0)


def test_demo_file_three_angles(dump):
    path = ROOT / 'webapp' / 'demo_R.dat'
    c = dump(path)
    assert c['angles'] == [65, 70, 75]
    _compare(c, read_reflection(path))
    # 顯示用的 Δ 是檔案原值（WVASE 慣例）
    first = _demo_rows()[0]
    assert c['delta_wvase'][0] == first[3]


@pytest.mark.parametrize('name,encode', [
    ('utf8_crlf', lambda t: t.encode('utf-8')),
    ('utf8_lf', lambda t: t.replace('\r\n', '\n').encode('utf-8')),
    ('utf8_cr_only', lambda t: t.replace('\r\n', '\r').encode('utf-8')),
    ('utf8_bom', lambda t: t.encode('utf-8-sig')),
    ('utf16_bom', lambda t: t.encode('utf-16')),
    ('utf16le_nobom', lambda t: t.encode('utf-16-le')),
    ('utf16be_nobom', lambda t: t.encode('utf-16-be')),
])
def test_encodings_match_python(dump, tmp_path, name, encode):
    rows = [r for r in _demo_rows() if r[1] == 70.0]
    path = tmp_path / f'{name}.dat'
    path.write_bytes(encode(_text(rows)))
    _compare(dump(path), read_reflection(path))


@pytest.mark.parametrize('unit_line,conv', [
    ('eV', lambda nm: 1239.841984 / nm),
    ('Å', lambda nm: nm * 10),
    ('um', lambda nm: nm / 1000),
    ('cm-1', lambda nm: 1e7 / nm),
    ('', lambda nm: nm),            # 沒有單位行 = nm
])
def test_units_match_python(dump, tmp_path, unit_line, conv):
    rows = [[conv(r[0])] + r[1:] for r in _demo_rows()]
    path = tmp_path / 'u.dat'
    path.write_text(_text(rows, unit_line=unit_line), encoding='utf-8')
    c, py = dump(path), read_reflection(path)
    _compare(c, py)
    assert c['wavelength'][0] == pytest.approx(300, rel=1e-6)


def test_tagged_E_lines_and_four_columns(dump, tmp_path):
    rows = _demo_rows()
    path = tmp_path / 'e.dat'
    path.write_text(_text(rows, tag='E '), encoding='utf-8')
    _compare(dump(path), read_reflection(path))
    # 只有 4 欄（沒有 σ）
    lines = HEADER + ['nm'] + [f'{r[0]} {r[1]} {r[2]} {r[3]}' for r in rows]
    path.write_text('\n'.join(lines), encoding='utf-8')
    c = dump(path)
    assert c['has_sigma'] is False
    _compare(c, read_reflection(path))


def test_errors(dump, tmp_path):
    rows = _demo_rows()
    # 不是 WVASE 原始檔
    p = tmp_path / 'plain.dat'
    p.write_text('nm Psi_65 Del_65\n300 1 2\n', encoding='utf-8')
    assert 'VASEmethod' in dump(p)['error']
    # 各角度波長不一致：Python 也丟錯
    bad = [r for r in rows if not (r[1] == 75.0 and r[0] == 300.0)]
    p = tmp_path / 'mismatch.dat'
    p.write_text(_text(bad), encoding='utf-8')
    assert 'AOI=75' in dump(p)['error']
    with pytest.raises(ValueError):
        read_reflection(p)
    # 不認得的單位行
    p = tmp_path / 'unit.dat'
    p.write_text(_text(rows, unit_line='furlong'), encoding='utf-8')
    assert 'furlong' in dump(p)['error']
    with pytest.raises(ValueError):
        read_reflection(p)
    # 穿透率檔
    p = tmp_path / 'pt.dat'
    p.write_text('t\nRTmethod[x]\nOriginal[t.dat]\nnm\npT 500 0 0.5 0.001\n', encoding='utf-8')
    assert '穿透' in dump(p)['error']
