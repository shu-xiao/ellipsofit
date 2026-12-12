"""Ψ、Δ 分開存的檔案（可沒有 header，用檔名分辨）：Python 與 JS 讀法一致"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ellipsometry.core.io import (angles_from_text, classify_psi_delta, read_psi_delta,  # noqa: E402
                                  read_reflection, read_reflection_files)

REF = read_reflection(ROOT / 'data/sample1_Au50_sapphire/R_wide.dat')
WVASE = lambda d: (180.0 - d) % 360.0          # tmm → WVASE 慣例（寫檔用）
TMM = lambda d: (180.0 - d + 180) % 360 - 180   # 讀回來應得到的值


def _fmt(rows):
    return '\n'.join(' '.join(f'{v:.6f}' for v in r) for r in rows) + '\n'


def _cols(kind):
    v = REF.psi if kind == 'psi' else WVASE(REF.delta)
    return v


def layouts():
    wl, A = REF.wavelength, REF.angles
    out = {}
    # 1) 每個角度一個檔，兩欄，角度在檔名
    out['per_angle'] = [(f'Au_{k}_{int(a)}.dat', _fmt(np.column_stack([wl, _cols(k)[:, j]])))
                        for k in ('psi', 'del') for j, a in enumerate(A)]
    # 2) 一個檔多欄，角度在檔名（15nm 不能被當角度）
    tag = '_'.join(str(int(a)) for a in A)
    out['wide_name'] = [(f'NbTiN15nm_{k}_{tag}.txt', _fmt(np.column_stack([wl, _cols(k)]))) for k in ('psi', 'delta')]
    # 3) 長格式：波長、角度、值，沒有 header，檔名只有 psi / del
    def long(k):
        return _fmt([[w, a, _cols(k)[i, j]] for j, a in enumerate(A) for i, w in enumerate(wl)])
    out['long'] = [('sample_psi.dat', long('psi')), ('sample_del.dat', long('del'))]
    # 4) 有 header（角度寫在 header），檔名沒角度
    hdr = 'nm ' + ' '.join(f'{a:g}' for a in A) + '\n'
    out['header'] = [('Psi.csv', hdr + _fmt(np.column_stack([wl, _cols('psi')])).replace(' ', ',')),
                     ('Delta.csv', hdr + _fmt(np.column_stack([wl, _cols('del')])).replace(' ', ','))]
    return out


def test_name_helpers():
    assert classify_psi_delta('model_psi_70.dat') == 'psi'
    assert classify_psi_delta('x_Delta.txt') == 'delta'
    assert classify_psi_delta('psi_del.dat') is None and classify_psi_delta('r.dat') is None
    assert angles_from_text('NbTiN15nm_psi_65_70_75') == [65, 70, 75]
    assert angles_from_text('20261212_del70') == [70]


@pytest.mark.parametrize('name', list(layouts()))
def test_layouts_python(name, tmp_path):
    paths = []
    for fn, text in layouts()[name]:
        (tmp_path / fn).write_text(text)
        paths.append(tmp_path / fn)
    d = read_reflection_files(paths)
    assert d.angles == list(REF.angles)
    assert np.allclose(d.wavelength, REF.wavelength)
    assert np.allclose(d.psi, REF.psi, atol=1e-5)
    assert np.allclose(d.delta, TMM(WVASE(REF.delta)), atol=1e-5)


def test_angle_override_and_errors():
    wl = REF.wavelength
    psi = [('a_psi.dat', _fmt(np.column_stack([wl, REF.psi[:, 1]])))]
    dl = [('a_del.dat', _fmt(np.column_stack([wl, REF.delta[:, 1]])))]
    with pytest.raises(ValueError, match='入射角'):
        read_psi_delta(psi, dl)
    d = read_psi_delta(psi, dl, angles=[70], wvase_delta=False)
    assert d.angles == [70.0] and np.allclose(d.delta[:, 0], REF.delta[:, 1])
    with pytest.raises(ValueError, match='Ψ 和 Δ'):
        read_psi_delta(psi, [], angles=[70])


def test_single_combined_file_unchanged():
    p = ROOT / 'data/sample1_Au50_sapphire/R_wide.dat'
    d = read_reflection_files([p])
    assert np.allclose(d.psi, REF.psi)


JS = r"""
const fs = require('fs'); global.self = global;
eval(fs.readFileSync(process.argv[2], 'utf8'));
const inp = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const out = {};
for (const [k, files] of Object.entries(inp)) out[k] = EFCore.parsePsiDelta(files.map(([name, text]) => ({name, text})));
fs.writeFileSync(process.argv[4], JSON.stringify(out));
"""


@pytest.mark.skipif(shutil.which('node') is None, reason='需要 node')
def test_js_matches_python(tmp_path):
    L = layouts()
    (tmp_path / 'r.js').write_text(JS)
    (tmp_path / 'in.json').write_text(json.dumps(L))
    subprocess.run(['node', str(tmp_path / 'r.js'), str(ROOT / 'webapp/core.js'), str(tmp_path / 'in.json'),
                    str(tmp_path / 'out.json')], check=True)
    js = json.loads((tmp_path / 'out.json').read_text())
    for k, files in L.items():
        py = read_psi_delta([f for f in files if classify_psi_delta(f[0]) == 'psi'],
                            [f for f in files if classify_psi_delta(f[0]) == 'delta'])
        assert js[k]['angles'] == py.angles, k
        assert np.allclose(js[k]['psi'], py.psi) and np.allclose(js[k]['delta'], py.delta), k
