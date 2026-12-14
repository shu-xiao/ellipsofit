"""審查剩餘小項回歸測試：#13（worker.js 不用 Pyodide 私有 API）、#15（HC 常數統一、PolynomialNK 的 k < 0 梯度）"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from ellipsometry.core.dispersion import PolynomialNK, create_dispersion
from ellipsometry.core.units import HC_eVnm

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / 'webapp'
sys.path.insert(0, str(WEB))


# ---- #15：λ ↔ E 換算全專案只用 units.HC_eVnm ----

def test_no_stray_hc_literals_in_code():
    """webapi.py / core.js / index.html / gui/app.py 不再寫死 1239.84xxx（說明文字裡的 1239.84 除外）"""
    pat = re.compile(r'1239\.84\d*')
    files = {
        WEB / 'webapi.py': [],
        WEB / 'core.js': ['const HC = 1239.841984;'],   # core.js 唯一的定義，等於 units.HC_eVnm
        WEB / 'index.html': [],
        ROOT / 'gui' / 'app.py': [],
    }
    for f, allowed in files.items():
        for ln, line in enumerate(f.read_text(encoding='utf-8').splitlines(), 1):
            if not pat.search(line) or any(a in line for a in allowed):
                continue
            # index.html 給 AI 的格式說明與座標軸刻度文字（整數 nm 標籤）不是計算用
            if f.name == 'index.html' and ('nm = 1239.84 / eV' in line or 'Math.round(' in line):
                continue
            pytest.fail(f'{f.name}:{ln} 仍寫死 HC：{line.strip()}')


def test_core_js_hc_matches_units():
    m = re.search(r'const HC = ([0-9.]+);', (WEB / 'core.js').read_text(encoding='utf-8'))
    assert m and float(m.group(1)) == HC_eVnm
    assert 'HC_EPS' not in (WEB / 'core.js').read_text(encoding='utf-8')


def test_webapi_material_eps_uses_units_hc():
    import webapi
    spec = {'model': 'gen_osc', 'layer': {'e1_offset': 2.0, 'egap': 0.0, 'poles': {}},
            'oscillators': [{'type': 'drude', 'amp': 30.0, 'br': 1.5},
                            {'type': 'lorentz', 'amp': 3.0, 'en': 3.0, 'br': 1.0}]}
    E = np.linspace(0.6, 5.0, 23)
    out = json.loads(webapi.material_eps(json.dumps(spec), json.dumps(E.tolist())))
    ref = create_dispersion(spec).n_complex(HC_eVnm / E) ** 2
    assert np.allclose(out['e1'], ref.real, rtol=1e-12, atol=1e-12)
    assert np.allclose(out['e2'], ref.imag, rtol=1e-12, atol=1e-12)


# ---- #15：PolynomialNK 在 k < 0 區段仍有梯度 ----

def test_polynomial_nk_positive_k_unchanged():
    wl = np.linspace(300, 1500, 40)
    m = PolynomialNK(n_coeffs=[1.8, 0.05], k_coeffs=[0.1, 0.02])
    E = HC_eVnm / wl
    nc = (1.8 + 0.05 * E) + 1j * (0.1 + 0.02 * E)
    assert np.allclose(m.epsilon(wl), nc * nc, rtol=1e-14, atol=0)


def test_polynomial_nk_negative_k_has_gradient_and_stays_physical():
    wl = np.linspace(300, 1500, 40)

    def eps(b0):
        return PolynomialNK(n_coeffs=[1.8], k_coeffs=[b0, 0.01]).epsilon(wl)

    b0 = -0.2          # 整段 k < 0（E ≤ 4.2 eV 時 b0 + 0.01·E < 0）
    e = eps(b0)
    assert np.all(e.imag >= 0), 'ε2 必須 ≥ 0（k ≥ 0）'
    h = 1e-6
    grad = (eps(b0 + h) - eps(b0 - h)) / (2 * h)
    assert np.all(np.abs(grad) > 1e-3), 'k < 0 區段對 k 係數的梯度不應為 0（舊版 np.maximum 會讓 Jacobian 消失）'


def test_polynomial_nk_fit_recovers_from_negative_k_start():
    """係數起點讓 k 整段為負時，Fitter 仍能把 k 拉回正確值（舊版夾在 0 時梯度為 0、卡在起點）"""
    from scipy.optimize import least_squares
    wl = np.linspace(300, 1500, 60)
    target = PolynomialNK(n_coeffs=[1.8], k_coeffs=[0.3]).epsilon(wl)

    def resid(p):
        d = PolynomialNK(n_coeffs=[1.8], k_coeffs=[p[0]]).epsilon(wl) - target
        return np.concatenate([d.real, d.imag])

    r = least_squares(resid, x0=[-0.5])
    assert abs(abs(r.x[0]) - 0.3) < 1e-6
    assert np.max(np.abs(resid(r.x))) < 1e-8


# ---- #13：worker.js 只用 Pyodide 公開 API ----

def test_worker_uses_only_public_pyodide_api():
    js = (WEB / 'worker.js').read_text(encoding='utf-8')
    code = '\n'.join(l for l in js.splitlines() if not l.lstrip().startswith('//'))
    assert '._api' not in code, 'worker.js 不應使用 Pyodide 私有 API（py._api）'
    assert 'py.loadPackage(' in code
    assert 'py.unpackArchive(' in code
    # loadPackage 依 pyodide-lock.json 要 .whl，主機上存成 .whl.wasm，fetch 攔截要改寫網址
    assert ".endsWith('.whl')" in code and "+ '.wasm'" in code
    # scipy 在 build_bundle.py 瘦身過，sha256 和 lock 檔不同，所以要關掉完整性檢查
    assert 'checkIntegrity: false' in code


def test_worker_wheels_match_bundle_and_lock_names():
    """worker.js 的 WHEELS 與 build_bundle.py 發佈的檔名一致；loadPackage 的套件都在 WHEELS 裡"""
    js = (WEB / 'worker.js').read_text(encoding='utf-8')
    wheels = re.findall(r"'([\w.\-]+\.whl)'", js.split('const WHEELS = [')[1].split('];')[0])
    bundle = (WEB / 'build_bundle.py').read_text(encoding='utf-8')
    renamed = re.findall(r"'([\w.\-]+\.whl)'", bundle.split('PYODIDE_RENAMED = [')[1].split(']')[0])
    assert sorted(wheels) == sorted(renamed)
    pkgs = re.findall(r"'(\w+)'", js.split("const pkgs = [")[1].split('];')[0])
    names = {w.split('-')[0].lower() for w in wheels}
    assert set(pkgs) <= names
    # 純 Python 的走 unpackArchive，含 .so 的走 loadPackage，兩邊加起來涵蓋全部 wheel
    pure = {w.split('-')[0].lower() for w in wheels if w.endswith('-none-any.whl')}
    assert set(pkgs) | pure == names
