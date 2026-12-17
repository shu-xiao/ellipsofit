"""回歸測試：T 擬合全 0 / 100× 問題、CSV UTF-8 BOM 防 Excel 亂碼、圖例右移避免與 ENZ 重疊"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from ellipsometry.core import io as ef_io
from ellipsometry.core.dispersion import MaterialLibrary
from ellipsometry.core.tmm_calc import Layer, calculate

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / 'webapp'
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(WEB))


def test_transmission_on_infinite_transparent_substrate_not_flat_zero():
    """基板厚度未填（infinite）時，計算穿透 T 不可回傳全 0 水平線"""
    wl = np.linspace(400.0, 1200.0, 21)
    layers = [
        Layer(name='air', material=MaterialLibrary.get('air'), thickness_nm=np.inf),
        Layer(name='film', material=MaterialLibrary.get('SiO2'), thickness_nm=50.0, coherent=True),
        Layer(name='sub', material=MaterialLibrary.get('Al2O3'), thickness_nm=np.inf, coherent=False),
    ]
    res = calculate(layers, wl, [70.0], compute_transmission=True)
    assert res.T is not None
    assert np.all(res.T > 0.7) and np.all(res.T < 1.0), res.T

    # 不透明基板（Si 在短波長）仍應趨近 0
    layers_si = [layers[0], layers[1], Layer(name='sub', material=MaterialLibrary.get('Si'), thickness_nm=np.inf)]
    res_si = calculate(layers_si, np.array([400.0, 500.0]), [70.0], compute_transmission=True)
    assert np.all(res_si.T < 1e-6), res_si.T


def test_wvase_pt_never_auto_divides_100(tmp_path):
    """WVASE pT/sT/uT 依手冊 Vol4 p.13 一律是 0–1 分數：數值 > 1.5 時 auto 也不自動除以 100，
    只有使用者明確指定 percent 才除（舊版會自動除，違反這條規則）"""
    p_pct = tmp_path / 'wvase_pct.dat'
    p_pct.write_text(
        't\nRTmethod[PolRT=0.00]\nOriginal[t.dat]\nnm\n'
        'pT\t400\t0\t32.5\t0.1\n'
        'pT\t800\t0\t18.0\t0.1\n',
        encoding='utf-8',
    )
    t = ef_io.read_transmission(p_pct)
    assert t.unit == 'fraction'
    np.testing.assert_allclose(t.T, [32.5, 18.0], rtol=1e-9)
    t_pct = ef_io.read_transmission(p_pct, unit='percent')
    assert t_pct.unit == 'percent'
    np.testing.assert_allclose(t_pct.T, [0.325, 0.18], rtol=1e-9)

    if shutil.which('node'):
        script = (
            "const fs = require('fs'); global.self = global;\n"
            f"eval(fs.readFileSync({json.dumps(str(WEB / 'core.js'))}, 'utf8'));\n"
            f"console.log(JSON.stringify(self.EFCore.parseTransmission({json.dumps(p_pct.read_text(encoding='utf-8'))})));\n"
        )
        js = json.loads(subprocess.check_output([shutil.which('node'), '-e', script], text=True, encoding='utf-8'))
        assert js['unit'] == 'fraction'
        np.testing.assert_allclose(js['T'], [32.5, 18.0], rtol=1e-9)


def test_csv_utf8_bom_and_legend_clear_of_enz_and_modebar():
    import make_standalone
    src = (WEB / 'index.html').read_text(encoding='utf-8')
    assert "nav.modebar{" in src
    assert "legend:{orientation:'h', x:0, xanchor:'left', y:1.15" in src
    assert "r:hasY2 ? 56 : 16" in src
    assert "return L.join('\\r\\n');" in src
    assert "\\uFEFF" in src
    standalone = make_standalone.transform(src)
    assert "\\uFEFF" in standalone
    assert "text/csv;charset=utf-8" in standalone
