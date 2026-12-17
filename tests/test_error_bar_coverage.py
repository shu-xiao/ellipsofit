"""±90% 誤差棒的 Monte Carlo 覆蓋率（慢測試，一般 CI 不跑；nightly.yml 在程式碼有變動時跑，`pytest -m slow`）

同一個合成金屬膜模型產生 400 組帶雜訊的資料，各自擬合，數「真值落在 擬合值 ± 誤差棒」的比例。
90% 誤差棒應該有約 90% 覆蓋：
- params_stat90（依實際權重推算的統計誤差）：有無穿透 T、20 nm 與 10 nm 都要在 85–95%。
- params_fom90（WVASE 定義）：沒有 T 時與 stat90 幾乎相同（stat90 的 Ψ、Δ 各自估變異數，FOM90 用合併 MSE）；有 T 且 T 權重 100% 時 WVASE 的定義本來就偏小，
  只記錄數字（印出），並檢查沒有整個崩掉。設了角度／波長權重時 FOM90 也偏小（WVASE 定義假設權重 = 1/σ²），
  stat90 仍要在 85–95%。
- 沿波長相關的雜訊（AR(1)，ρ = 0.7）：stat90 假設白雜訊而偏窄；params_stat90_ar1（ρ 扣小樣本偏差）要在 83–95%
  （AR(1) 修正本身是近似：ρ 由擬合殘差估計，擬合吸收掉一部分相關，覆蓋率略低於 90%）。白雜訊時不能過寬。
二項分佈 n=400、p=0.9 的標準差約 1.5%，85–95% 約是 ±3.3σ。
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ellipsometry.core.fitter import Fitter  # noqa: E402
from ellipsometry.core.generate import generate_data  # noqa: E402
from test_stat_errors import ANG, NOISE, WL, metal_cfg  # noqa: E402

pytestmark = pytest.mark.slow

N = 400
LO, HI = 0.85, 0.95


def _ar1_noise(rng, shape, sd, rho):
    """沿第 0 軸（波長）的 AR(1) 雜訊，邊際標準差 sd"""
    e = rng.normal(0, sd * np.sqrt(1 - rho * rho), shape)
    x = np.empty(shape)
    x[0] = rng.normal(0, sd, shape[1:])
    for i in range(1, shape[0]):
        x[i] = rho * x[i - 1] + e[i]
    return x


def _coverage(with_T, thk=20.0, T_weight=100.0, n=N, angle_weights=None, wl_weights=None,
              rho=0.0, return_ar1=False):
    truth = {'L1__thickness': thk, 'L1__oscillators_0__amp': 60.0,
             'L1__oscillators_0__br': 0.8, 'L1__oscillators_1__amp': 8.0}
    noise = {k: v for k, v in NOISE.items() if with_T or k != 'noise_T'}
    hit_s, hit_f, hit_a = [], [], []
    for s in range(n):
        if rho:
            # 沿波長相關的雜訊（ρ），σ 欄仍寫白雜訊的值
            d, T = generate_data(metal_cfg(thk), WL, ANG, include_T=with_T, seed=1,
                                 sigma_psi=NOISE['noise_psi'], sigma_delta=NOISE['noise_delta'],
                                 sigma_T=NOISE['noise_T'])
            rng = np.random.default_rng(5000 + s)
            d.psi = d.psi + _ar1_noise(rng, d.psi.shape, NOISE['noise_psi'], rho)
            d.delta = d.delta + _ar1_noise(rng, d.delta.shape, NOISE['noise_delta'], rho)
            if with_T:
                T.T = T.T + _ar1_noise(rng, (T.T.size, 1), NOISE['noise_T'], rho)[:, 0]
        else:
            d, T = generate_data(metal_cfg(thk), WL, ANG, include_T=with_T, seed=1000 + s, **noise)
        c = metal_cfg(thk)
        c['layers'][1]['thickness'] = thk * 1.05
        w = c['fit']['weighting']
        w['T_weight_percent'] = T_weight
        if angle_weights:
            w['angle_weights'] = angle_weights
        if wl_weights:
            w['wavelength_weights'] = wl_weights
        r = Fitter(c, d, T if with_T else None).fit(verbose=False)
        assert set(r.params_stat90) == set(truth)
        assert not r.params_undetermined
        dev = np.array([abs(r.params[k] - truth[k]) for k in truth])
        hit_s.append(dev <= np.array([r.params_stat90[k] for k in truth]))
        hit_f.append(dev <= np.array([r.params_fom90[k] for k in truth]))
        hit_a.append(dev <= np.array([r.params_stat90_ar1[k] for k in truth]))
    names = [k.split('__', 1)[1] for k in truth]
    cs, cf, ca = np.mean(hit_s, axis=0), np.mean(hit_f, axis=0), np.mean(hit_a, axis=0)
    print(f'\nT={with_T} thk={thk} T_weight={T_weight}% angle_w={angle_weights} wl_w={wl_weights} '
          f'rho={rho}  n={n}')
    print('  stat90     coverage', dict(zip(names, cs.round(3))))
    print('  fom90      coverage', dict(zip(names, cf.round(3))))
    print('  stat90_ar1 coverage', dict(zip(names, ca.round(3))))
    if return_ar1:
        return names, cs, cf, ca
    return names, cs, cf


def test_coverage_without_T():
    names, cs, cf = _coverage(with_T=False)
    assert np.all((cs > LO) & (cs < HI)), dict(zip(names, cs))
    # 沒有 T 時 FOM90 ≈ stat90，但不再逐位相等：stat90 依「Ψ / Δ」分組各自估雜訊變異數
    # （v_Ψ、v_Δ 各約 513 點），FOM90 是 WVASE 的合併 MSE。σ 比例正確時兩者期望值相同，
    # 但每次擬合兩者會有小抖動（實測 60 次擬合 fom90/stat90 比值平均 0.999–1.002、標準差 0.03–0.7%），
    # 剛好落在誤差棒邊界上的極少數擬合會一邊算命中、一邊不算（CI 曾見 0.925 vs 0.9225，即 400 次中差 1 次）。
    # 容差 0.01 = 400 次中最多差 4 次；若分組造成系統性偏差（例如 dof 扣錯），差距會遠大於此。
    np.testing.assert_allclose(cf, cs, rtol=0, atol=0.01)


@pytest.mark.parametrize('thk', [20.0, 10.0])
def test_coverage_with_T(thk):
    names, cs, cf = _coverage(with_T=True, thk=thk)
    assert np.all((cs > LO) & (cs < HI)), dict(zip(names, cs))
    # WVASE 的 FOM90 有 T 時偏小（20 nm 約 75–93%）：只防止整個崩掉，不當成 90% 誤差棒
    assert np.all(cf > 0.6), dict(zip(names, cf))


def test_coverage_with_low_T_weight():
    names, cs, cf = _coverage(with_T=True, T_weight=20.0)
    assert np.all((cs > LO) & (cs < HI)), dict(zip(names, cs))


# ---- 加權：WVASE FOM90 假設權重 = 1/σ²，設了角度／波長權重就偏小；stat90 依實際權重推算 ----
ANGLE_W = {65.0: 1.0, 70.0: 4.0, 75.0: 0.25}
WL_W = [{'range': [300.0, 700.0], 'weight': 10.0}]


@pytest.mark.parametrize('kind', ['angle', 'wavelength'])
def test_coverage_with_weights(kind):
    kw = {'angle_weights': ANGLE_W} if kind == 'angle' else {'wl_weights': WL_W}
    names, cs, cf = _coverage(with_T=False, **kw)
    assert np.all((cs > LO) & (cs < HI)), dict(zip(names, cs))
    assert np.mean(cf) < np.mean(cs), dict(zip(names, cf))      # WVASE FOM 偏小（畫面標 ⚠）


def test_coverage_with_T_and_angle_weights():
    names, cs, cf = _coverage(with_T=True, angle_weights=ANGLE_W)
    assert np.all((cs > LO) & (cs < HI)), dict(zip(names, cs))


# ---- 沿波長相關的雜訊：stat90 假設白雜訊會偏窄；stat90_ar1 以 AR(1) 修正 ----
@pytest.mark.parametrize('with_T', [False, True])
def test_coverage_correlated_noise(with_T):
    names, cs, cf, ca = _coverage(with_T=with_T, rho=0.7, return_ar1=True)
    assert np.all(cs < 0.75), dict(zip(names, cs))               # 白雜訊假設的誤差棒明顯偏窄
    assert np.all((ca > 0.83) & (ca < HI)), dict(zip(names, ca))


def test_ar1_no_overcoverage_on_white_noise():
    names, cs, cf, ca = _coverage(with_T=False, return_ar1=True)
    assert np.all(ca < 0.96), dict(zip(names, ca))
    assert np.all(ca >= cs - 1e-12)


# ---- TL 薄膜、有 Ψ≈86–88° 的點：0.001 前向差分讓擬合停在偏掉的點、FOM90 偏小 ----
# 修正前：Eg 偏差 +1.2σ，stat90 覆蓋 54%、FOM90 16%。wvase 引擎停下後用準確 Jacobian 精修
# （convergence.polish），stat90 也用準確 J；FOM90 照 WVASE 定義保留，只印出。
def test_coverage_tauc_lorentz_near_90deg_psi():
    from test_tl_polish import TL_TRUE, tl_data, tl_start_cfg
    import warnings
    keys = list(TL_TRUE)
    hit_s, hit_f = [], []
    for s in range(N):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            r = Fitter(tl_start_cfg(), tl_data(7000 + s), None).fit(verbose=False)
        dev = np.array([abs(r.params[k] - TL_TRUE[k]) for k in keys])
        hit_s.append(dev <= np.array([r.params_stat90[k] for k in keys]))
        hit_f.append(dev <= np.array([r.params_fom90[k] for k in keys]))
    cs, cf = np.mean(hit_s, axis=0), np.mean(hit_f, axis=0)
    names = [k.split('__', 1)[1] for k in keys]
    print('\nTL near-90° Ψ  n=', N)
    for nm, a, b in zip(names, cs, cf):
        print(f'  {nm:>22}: stat90 {a:.3f}   FOM90(WVASE) {b:.3f}')
    assert np.all((cs > LO) & (cs < HI)), dict(zip(names, cs))


# ---- σ 欄和實際雜訊不符：stat90 依「樣品 × {Ψ, Δ, %Depol, T}」各自估雜訊 ----
# 舊版橢偏整組一個變異數：Ψ 實際 0.01、Δ 實際 0.3（σ 欄 0.05／0.1）時覆蓋率 0.85–0.95 亂跳；
# 多樣品雜訊差 4 倍時 0.75（雜訊大的樣品）／1.00（乾淨的樣品）。分組後都回到約 90%。
@pytest.mark.parametrize('with_T', [False, True])
def test_coverage_psi_delta_noise_differs_from_sigma(with_T):
    import warnings
    truth = {'L1__thickness': 20.0, 'L1__oscillators_0__amp': 60.0,
             'L1__oscillators_0__br': 0.8, 'L1__oscillators_1__amp': 8.0}
    hit = []
    for s in range(N):
        d, T = generate_data(metal_cfg(20.0), WL, ANG, include_T=with_T, seed=1,
                             sigma_psi=NOISE['noise_psi'], sigma_delta=NOISE['noise_delta'],
                             sigma_T=NOISE['noise_T'])
        rng = np.random.default_rng(9000 + s)
        d.psi = d.psi + rng.normal(0, 0.01, d.psi.shape)
        d.delta = d.delta + rng.normal(0, 0.3, d.delta.shape)
        if with_T:
            T.T = T.T + rng.normal(0, NOISE['noise_T'], T.T.shape)
        c = metal_cfg(20.0)
        c['layers'][1]['thickness'] = 21.0
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            r = Fitter(c, d, T if with_T else None).fit(verbose=False)
        dev = np.array([abs(r.params[k] - truth[k]) for k in truth])
        hit.append(dev <= np.array([r.params_stat90[k] for k in truth]))
    cs = np.mean(hit, axis=0)
    names = [k.split('__', 1)[1] for k in truth]
    print(f'\nΨ/Δ noise ≠ σ  T={with_T}  n={N}: ' + '  '.join(f'{a} {b:.3f}' for a, b in zip(names, cs)))
    assert np.all((cs > LO) & (cs < HI)), dict(zip(names, cs))


def test_coverage_multisample_different_noise():
    import warnings
    from ellipsometry.core.multifit import MultiFitter
    from test_multisample import ANG as ANG_M, WL as WL_M, film_cfg
    truth = {'S0__L1__thickness': 15.0, 'S1__L1__thickness': 45.0, 'S0__L1__oscillators_0__amp': 4.0}
    noise = [(0.04, 0.10), (0.01, 0.025)]           # σ 欄兩個樣品都寫 0.02／0.05
    hit = []
    for s in range(N):
        samples = []
        for k, (d_true, d_start) in enumerate([(15.0, 20.0), (45.0, 40.0)]):
            data, _ = generate_data(film_cfg(d_true, 4.0), WL_M, ANG_M, seed=1,
                                    sigma_psi=0.02, sigma_delta=0.05)
            rng = np.random.default_rng(20000 + 2 * s + k)
            data.psi = data.psi + rng.normal(0, noise[k][0], data.psi.shape)
            data.delta = data.delta + rng.normal(0, noise[k][1], data.delta.shape)
            samples.append({'config': film_cfg(d_start, 3.5), 'data': data})
        mf = MultiFitter(samples, couplings=[{'param': 'S1__L1__oscillators_0__amp',
                                              'to': 'S0__L1__oscillators_0__amp'}])
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            r = mf.fit(verbose=False)
        dev = np.array([abs(r.params[k] - truth[k]) for k in truth])
        hit.append(dev <= np.array([r.params_stat90[k] for k in truth]))
    cs = np.mean(hit, axis=0)
    print(f'\nmulti-sample noise ×4  n={N}: ' + '  '.join(f'{a} {b:.3f}' for a, b in zip(truth, cs)))
    assert np.all((cs > LO) & (cs < HI)), dict(zip(truth, cs))


def test_coverage_profile_likelihood_psi_delta_noise_differs_from_sigma():
    """Profile 90% 區間：σ 欄 Ψ 0.05／Δ 0.1、實際 0.01／0.3。舊版（單一 χ²、不重新標定）只涵蓋 30–37%；
    分組 deviance + 依殘差重新標定各組 σ 後重擬，回到約 90%（n=300，profile 較慢）"""
    import warnings
    import ellipsometry.core.advanced as adv
    n = 300
    hit = []
    for s in range(n):
        d, _ = generate_data(metal_cfg(20.0), WL, ANG, include_T=False, seed=1,
                             sigma_psi=NOISE['noise_psi'], sigma_delta=NOISE['noise_delta'])
        rng = np.random.default_rng(50000 + s)
        d.psi = d.psi + rng.normal(0, 0.01, d.psi.shape)
        d.delta = d.delta + rng.normal(0, 0.3, d.delta.shape)
        c = metal_cfg(20.0)
        c['layers'][1]['thickness'] = 21.0
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            out = adv.profile_likelihood(c, d, None, 'L1__thickness', n=9)
        lo, hi = out['ci90']
        hit.append(lo is not None and hi is not None and lo <= 20.0 <= hi)
    cov = float(np.mean(hit))
    print(f'\nprofile thickness, Ψ/Δ noise ≠ σ, n={n}: {cov:.3f}')
    assert LO < cov < HI, cov


def _profile_coverage(with_T, seed0, wl_weights=None, n=250,
                      params=('L1__thickness', 'L1__oscillators_0__br')):
    """Profile 90% 區間覆蓋率（σ 欄 = 實際雜訊）。重擬的目標函數必須和 deviance 一致（不含使用者
    權重與 T_weight）：修正前有 T 時約 0.84、有波長權重時約 0.78（偏窄）"""
    import warnings
    import ellipsometry.core.advanced as adv
    truth = {'L1__thickness': 20.0, 'L1__oscillators_0__br': 0.8, 'L1__oscillators_0__amp': 60.0}
    noise = {k: v for k, v in NOISE.items() if with_T or k != 'noise_T'}
    hit = {k: [] for k in params}
    for s in range(n):
        d, T = generate_data(metal_cfg(20.0), WL, ANG, include_T=with_T, seed=seed0 + s, **noise)
        c = metal_cfg(20.0)
        c['layers'][1]['thickness'] = 21.0
        if wl_weights:
            c['fit']['weighting']['wavelength_weights'] = wl_weights
        for k in params:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                out = adv.profile_likelihood(c, d, T if with_T else None, k, n=9)
            lo, hi = out['ci90']
            hit[k].append(lo is not None and hi is not None and lo <= truth[k] <= hi)
    cov = {k: float(np.mean(v)) for k, v in hit.items()}
    print(f'\nprofile T={with_T} wl_w={wl_weights} n={n}: {cov}')
    return cov


def test_coverage_profile_likelihood_with_T():
    cov = _profile_coverage(with_T=True, seed0=70000)
    assert all(LO < v < HI for v in cov.values()), cov


def test_coverage_profile_likelihood_with_wavelength_weights():
    cov = _profile_coverage(with_T=False, seed0=80000, wl_weights=WL_W)
    assert all(LO < v < HI for v in cov.values()), cov


def test_coverage_hc3_noise_varies_with_wavelength():
    """σ 欄寫定值，實際雜訊沿波長 3× → 0.3×：stat90 假設同組雜訊相同而偏窄（實測 0.73–0.76），
    params_stat90_hc3 每點用自己的殘差推算，要在 85–95%"""
    import warnings
    truth = {'L1__thickness': 20.0, 'L1__oscillators_0__amp': 60.0,
             'L1__oscillators_0__br': 0.8, 'L1__oscillators_1__amp': 8.0}
    prof = np.interp(WL, [WL.min(), WL.max()], [3.0, 0.3])[:, None]
    n = 300
    hit_s, hit_h = [], []
    for s in range(n):
        d, _ = generate_data(metal_cfg(20.0), WL, ANG, include_T=False, seed=1,
                             sigma_psi=NOISE['noise_psi'], sigma_delta=NOISE['noise_delta'])
        rng = np.random.default_rng(30000 + s)
        d.psi = d.psi + rng.normal(0, 1, d.psi.shape) * NOISE['noise_psi'] * prof
        d.delta = d.delta + rng.normal(0, 1, d.delta.shape) * NOISE['noise_delta'] * prof
        c = metal_cfg(20.0)
        c['layers'][1]['thickness'] = 21.0
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            r = Fitter(c, d, None).fit(verbose=False)
        dev = np.array([abs(r.params[k] - truth[k]) for k in truth])
        hit_s.append(dev <= np.array([r.params_stat90[k] for k in truth]))
        hit_h.append(dev <= np.array([r.params_stat90_hc3[k] for k in truth]))
    cs, ch = np.mean(hit_s, axis=0), np.mean(hit_h, axis=0)
    names = [k.split('__', 1)[1] for k in truth]
    print(f'\nnoise ∝ wavelength profile, n={n}: stat90 ' + '  '.join(f'{a} {b:.3f}' for a, b in zip(names, cs))
          + ' | hc3 ' + '  '.join(f'{a} {b:.3f}' for a, b in zip(names, ch)))
    assert np.all((ch > LO) & (ch < HI)), dict(zip(names, ch))
    assert np.all(cs < LO), dict(zip(names, cs))     # 確認這個情境真的讓 stat90 偏窄
