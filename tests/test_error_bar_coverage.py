"""±90% 誤差棒的 Monte Carlo 覆蓋率（慢測試，PR CI 不跑，每晚跑；`pytest -m slow`）

同一個合成金屬膜模型產生 400 組帶雜訊的資料，各自擬合，數「真值落在 擬合值 ± 誤差棒」的比例。
90% 誤差棒應該有約 90% 覆蓋：
- params_stat90（依實際權重推算的統計誤差）：有無穿透 T、20 nm 與 10 nm 都要在 85–95%。
- params_fom90（WVASE 定義）：沒有 T 時與 stat90 相同；有 T 且 T 權重 100% 時 WVASE 的定義本來就偏小，
  只記錄數字（印出），並檢查沒有整個崩掉。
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


def _coverage(with_T, thk=20.0, T_weight=100.0, n=N):
    truth = {'L1__thickness': thk, 'L1__oscillators_0__amp': 60.0,
             'L1__oscillators_0__br': 0.8, 'L1__oscillators_1__amp': 8.0}
    noise = {k: v for k, v in NOISE.items() if with_T or k != 'noise_T'}
    hit_s, hit_f = [], []
    for s in range(n):
        d, T = generate_data(metal_cfg(thk), WL, ANG, include_T=with_T, seed=1000 + s, **noise)
        c = metal_cfg(thk)
        c['layers'][1]['thickness'] = thk * 1.05
        c['fit']['weighting']['T_weight_percent'] = T_weight
        r = Fitter(c, d, T if with_T else None).fit(verbose=False)
        assert set(r.params_stat90) == set(truth)
        dev = np.array([abs(r.params[k] - truth[k]) for k in truth])
        hit_s.append(dev <= np.array([r.params_stat90[k] for k in truth]))
        hit_f.append(dev <= np.array([r.params_fom90[k] for k in truth]))
    names = [k.split('__', 1)[1] for k in truth]
    cs, cf = np.mean(hit_s, axis=0), np.mean(hit_f, axis=0)
    print(f'\nT={with_T} thk={thk} T_weight={T_weight}%  n={n}')
    print('  stat90 coverage', dict(zip(names, cs.round(3))))
    print('  fom90  coverage', dict(zip(names, cf.round(3))))
    return names, cs, cf


def test_coverage_without_T():
    names, cs, cf = _coverage(with_T=False)
    assert np.all((cs > LO) & (cs < HI)), dict(zip(names, cs))
    np.testing.assert_allclose(cf, cs)                  # 沒有 T 時 FOM90 = stat90


@pytest.mark.parametrize('thk', [20.0, 10.0])
def test_coverage_with_T(thk):
    names, cs, cf = _coverage(with_T=True, thk=thk)
    assert np.all((cs > LO) & (cs < HI)), dict(zip(names, cs))
    # WVASE 的 FOM90 有 T 時偏小（20 nm 約 75–93%）：只防止整個崩掉，不當成 90% 誤差棒
    assert np.all(cf > 0.6), dict(zip(names, cf))


def test_coverage_with_low_T_weight():
    names, cs, cf = _coverage(with_T=True, T_weight=20.0)
    assert np.all((cs > LO) & (cs < HI)), dict(zip(names, cs))
