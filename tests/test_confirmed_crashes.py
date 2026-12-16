"""外部審查實測重現的崩潰／靜默錯誤：epsfcn、n_vary=0、DE 中止、固定值超界被截斷、
WVASE 單字樣品名、非相干 fallback 的 backside 與單軸、XSS 與 token 封裝"""
import os
import re
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'webapp'))

from ellipsometry.core import advanced, io  # noqa: E402
from ellipsometry.core.dispersion import MaterialLibrary as ML, Uniaxial  # noqa: E402
from ellipsometry.core.fitter import Fitter, fix_param_at  # noqa: E402
from ellipsometry.core.generate import generate_data  # noqa: E402
from ellipsometry.core.tmm_calc import Layer, calculate  # noqa: E402


def _cfg(fit_thk=True, fit_A=True, **fit):
    c = {'layers': [
        {'name': 'air', 'material': 'air', 'thickness': 'infinite'},
        {'name': 'film', 'thickness': 100.0, 'fit_thickness': fit_thk, 'thickness_bounds': [50, 150],
         'material': {'model': 'cauchy', 'params': {'A': 1.5, 'B': 0.005, 'C': 0.0},
                      'fit': ['A'] if fit_A else [], 'bounds': {'A': [1.0, 3.0]}}},
        {'name': 'sub', 'material': 'Si', 'thickness': 'infinite'}],
        'fit': {'target': 'both', 'engine': 'wvase', 'max_iter': 10}}
    c['fit'].update(fit)
    return c


@pytest.fixture(scope='module')
def data():
    d, _ = generate_data(_cfg(), np.linspace(500, 900, 9), [70], seed=0)
    return d


# ---------------------------------------------------------------- 擬合崩潰

def test_leastsq_robust_loss_with_derivative_increment(data):
    """leastsq + soft_l1 會自動換成 least_squares，不能再塞 MINPACK 專用的 epsfcn"""
    c = _cfg(engine='lmfit', method='leastsq', loss='soft_l1',
             convergence={'derivative_increment': 1e-3})
    r = Fitter(c, data).fit(verbose=False)
    assert np.isfinite(r.mse) and r.mse < 1.0


@pytest.mark.parametrize('extra', [
    {}, {'global': {'method': 'de'}}, {'global': {'method': 'grid'}},
    {'global': {'method': 'random'}}, {'engine': 'lmfit', 'method': 'least_squares'}])
def test_all_parameters_fixed(data, extra):
    """沒有可變參數時各種引擎／Global 都只算一次 MSE，不崩潰"""
    r = Fitter(_cfg(fit_thk=False, fit_A=False, **extra), data).fit(verbose=False)
    assert np.isfinite(r.mse) and r.mse < 1e-6


def test_de_abort_does_not_raise(data):
    r = Fitter(_cfg(**{'global': {'method': 'de'}}), data).fit(verbose=False, abort_check=lambda: True)
    assert np.isfinite(r.mse)


# ---------------------------------------------------------------- 超界截斷

def test_fix_param_at_widens_bounds():
    import lmfit
    p = lmfit.Parameters()
    p.add('d', value=100, min=50, max=150)
    fix_param_at(p['d'], 20)
    assert p['d'].value == 20 and not p['d'].vary
    fix_param_at(p['d'], 200)
    assert p['d'].value == 200


def test_thickness_scan_beyond_bounds_not_clipped(data):
    r = advanced.thickness_scan(_cfg(), data, None, 1, 20, 200, n=7, continuation=False, refine=0)
    mse = dict(zip(np.round(r['thickness'], 1), r['mse']))
    assert mse[20.0] != pytest.approx(mse[50.0])          # 以前都被夾到 50 nm
    assert mse[200.0] != pytest.approx(mse[170.0])


def test_profile_likelihood_beyond_bounds_not_clipped(data):
    pname = [n for n in Fitter(_cfg(), data).params if 'thick' in n.lower()][0]
    r = advanced.profile_likelihood(_cfg(), data, None, pname, values=[20, 50, 100, 150, 200])
    m = r['mse']
    assert m[0] != pytest.approx(m[1]) and m[3] != pytest.approx(m[4])
    assert m[2] == pytest.approx(min(m))


# ---------------------------------------------------------------- 讀檔

@pytest.mark.parametrize('first', ['SampleA', 'NbTiN_15nm', 'Sample A'])
def test_wvase_single_word_sample_name(tmp_path, first):
    body = 'VASEmethod[EllipsometerType=4]\nOriginal[...]\nnm\n' + \
           ''.join(f'{w} 70 30.0 120.0 0.01 0.05\n' for w in (500, 600, 700, 800, 900))
    p = tmp_path / 'x.dat'
    p.write_text(first + '\n' + body, encoding='utf-8')
    d = io.read_reflection(str(p))
    assert len(d.wavelength) == 5


def test_wvase_unit_first_line_rules():
    assert io.wvase_unit(['SampleA\n', 'eV\n']) == 'ev'
    assert io.wvase_unit(['nm\n']) == 'nm'                 # 手工檔第一行就是單位仍可用
    with pytest.raises(ValueError):
        io.wvase_unit(['comment\n', 'nmm\n'])              # 第二行起的錯字單位仍報錯


# ---------------------------------------------------------------- 非相干 fallback

WL = np.array([500.0, 700.0])


def _glass(mid):
    air, sio2, tio2 = ML.get('air'), ML.get('SiO2'), ML.get('TiO2')
    ls = [Layer('air', air, np.inf), Layer('film', tio2, 100.0)]
    if mid:
        # 與基板同材料的中間非相干層：介面無反射，物理上等同基板變厚
        ls.append(Layer('mid', sio2, 20000.0, coherent=False))
    return ls + [Layer('sub', sio2, 1e6, coherent=False)]


@pytest.mark.parametrize('bs', [{'n_reflections': 0}, {'n_reflections': np.inf},
                                {'n_reflections': np.inf, 'first_reflection': 0.5},
                                {'n_reflections': 0, 'first_reflection': 0.5}])
def test_fallback_backside_matches_vectorized(bs):
    ref = calculate(_glass(False), WL, [70], compute_transmission=False, backside=bs)
    fb = calculate(_glass(True), WL, [70], compute_transmission=False, backside=bs)
    np.testing.assert_allclose(fb.psi, ref.psi, atol=1e-8)
    np.testing.assert_allclose(fb.delta, ref.delta, atol=1e-7)
    np.testing.assert_allclose(fb.depol, ref.depol, atol=1e-10)


def test_fallback_default_backside_differs_from_all_reflections():
    a = calculate(_glass(True), WL, [70], compute_transmission=False)
    b = calculate(_glass(True), WL, [70], compute_transmission=False, backside={'n_reflections': np.inf})
    assert np.max(np.abs(a.psi - b.psi)) > 1.0


def test_fallback_rejects_uniaxial():
    air, si, sio2, tio2 = ML.get('air'), ML.get('Si'), ML.get('SiO2'), ML.get('TiO2')
    st = [Layer('air', air, np.inf), Layer('film', Uniaxial(ordinary=tio2, extraordinary=sio2), 100.0),
          Layer('mid', sio2, 20000.0, coherent=False), Layer('sub', si, np.inf)]
    with pytest.raises(ValueError, match='單軸'):
        calculate(st, WL, [70], compute_transmission=False)


# ---------------------------------------------------------------- 前端／桌面

def test_imported_n_iter_is_coerced_before_innerhtml():
    html = open(os.path.join(ROOT, 'webapp', 'index.html'), encoding='utf-8').read()
    assert '迭代次數<b>${r.n_iter}' not in html
    assert '迭代次數<b>${num(r.n_iter' in html


def test_desktop_token_not_global():
    import desktop
    a = desktop.ADAPTER
    assert re.search(r'\(\(\) => \{\s*const EF_TOKEN', a)
    import shutil
    import subprocess
    node = shutil.which('node')
    if node is None:
        pytest.skip('沒有 node，跳過語法檢查')
    js = a.replace('<script>', '').replace('</script>', '')
    p = subprocess.run([node, '--check', '-'], input=js.encode('utf-8'), capture_output=True)
    assert p.returncode == 0, p.stderr.decode('utf-8', 'replace')
