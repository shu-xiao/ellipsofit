"""簡易文字檔（兩欄 T、寬格式、Ψ/Δ 分開存檔）橫軸 eV 偵測與手動切換測試（Python + JS 雙核心一致）"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ellipsometry.core.io import read_psi_delta, read_reflection, read_transmission
from ellipsometry.core.units import HC_eVnm

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / 'webapp'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(WEB))


def _node_eval(js_expr: str, payload: dict):
    node = shutil.which('node')
    if not node:
        pytest.skip('需要 node 執行 core.js 一致性測試')
    script = (
        "const fs = require('fs'); global.self = global;\n"
        f"eval(fs.readFileSync({json.dumps(str(WEB / 'core.js'))}, 'utf8'));\n"
        f"const inp = {json.dumps(payload)};\n"
        f"console.log(JSON.stringify(({js_expr})(self.EFCore, inp)));\n"
    )
    out = subprocess.check_output([node, '-e', script], text=True, encoding='utf-8')
    return json.loads(out)


def test_simple_transmission_ev_header_and_default_nm(tmp_path):
    # 1) 表頭明示 eV → 自動換算成 nm 並遞增排序（同時測 %T）
    p_ev = tmp_path / 'T_ev.dat'
    p_ev.write_text('Energy(eV)\tT(%)\n1.0\t50.0\n2.0\t40.0\n4.0\t20.0\n', encoding='utf-8')
    t = read_transmission(p_ev)
    assert t.x_unit == 'ev'
    assert t.unit == 'percent'
    expected_wl = np.sort(HC_eVnm / np.array([1.0, 2.0, 4.0]))
    np.testing.assert_allclose(t.wavelength, expected_wl, rtol=1e-9)
    np.testing.assert_allclose(t.T, [0.20, 0.40, 0.50], rtol=1e-9)

    js = _node_eval('(C, d) => C.parseTransmission(d.txt)', {'txt': p_ev.read_text(encoding='utf-8')})
    assert js['x_unit'] == 'ev'
    np.testing.assert_allclose(js['wavelength'], t.wavelength, rtol=1e-9)
    np.testing.assert_allclose(js['T'], t.T, rtol=1e-9)

    # 2) 無表頭 → 預設維持 nm（不靠數值範圍猜 eV）
    p_nohdr = tmp_path / 'T_nohdr.dat'
    p_nohdr.write_text('1.0\t0.5\n2.0\t0.4\n4.0\t0.2\n', encoding='utf-8')
    t_def = read_transmission(p_nohdr)
    assert t_def.x_unit == 'nm'
    np.testing.assert_allclose(t_def.wavelength, [1.0, 2.0, 4.0])

    # 3) 手動指定 x_unit='eV' → 換算為 nm 並排序
    t_ov = read_transmission(p_nohdr, x_unit='eV')
    assert t_ov.x_unit == 'ev'
    np.testing.assert_allclose(t_ov.wavelength, expected_wl, rtol=1e-9)
    np.testing.assert_allclose(t_ov.T, [0.2, 0.4, 0.5], rtol=1e-9)

    js_ov = _node_eval('(C, d) => C.parseTransmission(d.txt, "auto", "ev")',
                       {'txt': p_nohdr.read_text(encoding='utf-8')})
    assert js_ov['x_unit'] == 'ev'
    np.testing.assert_allclose(js_ov['wavelength'], t_ov.wavelength, rtol=1e-9)


def test_wide_reflection_ev_header_and_override(tmp_path):
    p = tmp_path / 'wide_ev.dat'
    p.write_text(
        'eV\tPsi_70\tDel_70\n'
        '1.0\t20.0\t100.0\n'
        '2.0\t25.0\t120.0\n'
        '3.0\t30.0\t140.0\n',
        encoding='utf-8',
    )
    d = read_reflection(p)
    assert d.x_unit == 'ev'
    expected_wl = np.sort(HC_eVnm / np.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(d.wavelength, expected_wl, rtol=1e-9)
    np.testing.assert_allclose(d.psi[:, 0], [30.0, 25.0, 20.0])

    js = _node_eval('(C, x) => C.parseReflection(x.txt)', {'txt': p.read_text(encoding='utf-8')})
    assert js['x_unit'] == 'ev'
    np.testing.assert_allclose(js['wavelength'], d.wavelength, rtol=1e-9)
    np.testing.assert_allclose([r[0] for r in js['psi']], d.psi[:, 0])

    # 手動強制 nm
    d_nm = read_reflection(p, x_unit='nm')
    assert d_nm.x_unit == 'nm'
    np.testing.assert_allclose(d_nm.wavelength, [1.0, 2.0, 3.0])


def test_split_psi_delta_ev_and_default_nm(tmp_path):
    p_psi = tmp_path / 'S1_psi_70.dat'
    p_del = tmp_path / 'S1_del_70.dat'
    p_psi.write_text('% eV  Psi\n1.0  20.0\n2.0  25.0\n4.0  30.0\n', encoding='utf-8')
    p_del.write_text('% eV  Delta\n1.0  100.0\n2.0  120.0\n4.0  140.0\n', encoding='utf-8')

    d = read_psi_delta([p_psi], [p_del])
    assert d.x_unit == 'ev'
    expected_wl = np.sort(HC_eVnm / np.array([1.0, 2.0, 4.0]))
    np.testing.assert_allclose(d.wavelength, expected_wl, rtol=1e-9)
    np.testing.assert_allclose(d.psi[:, 0], [30.0, 25.0, 20.0])

    js = _node_eval(
        '(C, x) => C.parsePsiDelta(x.files)',
        {'files': [
            {'name': p_psi.name, 'text': p_psi.read_text(encoding='utf-8')},
            {'name': p_del.name, 'text': p_del.read_text(encoding='utf-8')},
        ]},
    )
    assert js['x_unit'] == 'ev'
    np.testing.assert_allclose(js['wavelength'], d.wavelength, rtol=1e-9)

    # 無表頭分開檔 → 預設 nm，手動指定 eV 才換算
    p_psi2 = tmp_path / 'S2_psi_70.dat'
    p_del2 = tmp_path / 'S2_del_70.dat'
    p_psi2.write_text('1.0  20.0\n2.0  25.0\n4.0  30.0\n', encoding='utf-8')
    p_del2.write_text('1.0  100.0\n2.0  120.0\n4.0  140.0\n', encoding='utf-8')
    d_def = read_psi_delta([p_psi2], [p_del2])
    assert d_def.x_unit == 'nm'
    np.testing.assert_allclose(d_def.wavelength, [1.0, 2.0, 4.0])
    d_ev = read_psi_delta([p_psi2], [p_del2], x_unit='eV')
    assert d_ev.x_unit == 'ev'
    np.testing.assert_allclose(d_ev.wavelength, expected_wl, rtol=1e-9)


def test_webapi_load_with_x_unit(tmp_path):
    import webapi
    p_t = tmp_path / 't_nohdr.dat'
    p_t.write_text('1.0 0.5\n2.0 0.4\n4.0 0.2\n', encoding='utf-8')
    out_def = json.loads(webapi.load_transmission(str(p_t)))
    assert out_def['x_unit'] == 'nm'
    assert out_def['wavelength'][0] == pytest.approx(1.0)
    out_ev = json.loads(webapi.load_transmission(str(p_t), 'auto', 'ev'))
    assert out_ev['x_unit'] == 'ev'
    assert out_ev['wavelength'][0] == pytest.approx(HC_eVnm / 4.0)
