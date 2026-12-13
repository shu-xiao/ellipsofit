"""Auto fit 穩健性：厚度多重解（多條厚度路線）與多餘振盪器修剪

合成 NbTiN 類金屬膜：e1 2.0 + Drude(30, 1.5) + Lorentz(4, 3.5, 2.0)，300–2000 nm、65/70/75°。
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from ellipsometry.core import autofit as af
from ellipsometry.core.autofit import quick_autofit, quick_spec, staged_autofit
from ellipsometry.core.generate import generate_data

WL = np.arange(300, 2001, 10.0)
AIR = {'name': 'air', 'material': 'air', 'thickness': 'infinite'}
SI = {'name': 'sub', 'material': 'Si', 'thickness': 'infinite'}
SAPPHIRE = {'name': 'sub', 'material': 'Al2O3', 'thickness': 5e5, 'coherent': False}
NBTIN = {'e1': 2.0, 'oscs': [{'type': 'drude', 'amp': 30.0, 'br': 1.5},
                             {'type': 'lorentz', 'amp': 4.0, 'en': 3.5, 'br': 2.0}], 'pole': None}


def _sim(thk, sub, include_T=False):
    truth = {'layers': [AIR, {'name': 'film', 'material': quick_spec(NBTIN, fit=False), 'thickness': thk,
                              'coherent': True}, sub], 'fit': {'target': 'both'}}
    d, T = generate_data(truth, WL, [65, 70, 75], noise_psi=0.02, noise_delta=0.05,
                         noise_T=0.001 if include_T else 0.0, include_T=include_T, seed=int(thk))
    start = {**truth, 'layers': [AIR, {'name': 'film', 'material': 'air', 'thickness': 10}, sub]}
    return start, d, T


# ---- 多條厚度路線 ----------------------------------------------------------

def test_full_metal_50nm_on_si_takes_the_right_thickness_branch():
    """舊版只跟粗掃 MSE 最低的一條路線：50 nm 在 Si 上（沒有 T）停在 25.1 nm、MSE 48"""
    start, d, _ = _sim(50.0, SI)
    out = staged_autofit(start, d, None, kind='metal', n_lorentz=3)
    best = out['candidates'][0]
    assert best['thickness'] == pytest.approx(50.0, abs=1.0)
    assert best['mse'] < 1.5


def test_full_simple_with_thickness_guess_escapes_dispersion_local_min():
    """有填大約厚度（3 個起點）時，舊版三個起點都被起始色散拉到 15.2 nm（MSE 20.8）"""
    start, d, _ = _sim(20.0, SI)
    out = staged_autofit(start, d, None, kind='simple', n_lorentz=3, opts={'thickness_guess': 20})
    best = out['candidates'][0]
    assert best['thickness'] == pytest.approx(20.0, abs=0.5)
    assert best['mse'] < 1.5


@pytest.mark.parametrize('thk,sub,with_T', [(5.0, SAPPHIRE, True), (5.0, SI, False)])
def test_ultrathin_metal_full_and_staged_agree(thk, sub, with_T):
    start, d, T = _sim(thk, sub, with_T)
    for kind in ('metal', 'simple'):
        best = staged_autofit(start, d, T, kind=kind, n_lorentz=3)['candidates'][0]
        assert best['thickness'] == pytest.approx(thk, abs=0.3), kind
        assert best['mse'] < 1.6, kind


def test_distinct_by_thk_and_rival():
    items = [(1.0, 20.0), (1.02, 21.0), (1.05, 35.0), (1.5, 8.0), (2.0, 36.0)]
    picks = af._distinct_by_thk(items, lambda p: p[1])
    assert [p[1] for p in picks] == [20.0, 35.0, 8.0]          # 21 和 20 同一條、36 和 35 同一條
    rv = af._rival(picks, lambda p: p[1], lambda p: p[0])
    assert rv is not None and rv['thickness'] == 35.0 and rv['gap'] == pytest.approx(0.05)
    assert af._rival([(1.0, 20.0), (1.5, 35.0)], lambda p: p[1], lambda p: p[0]) is None
    assert af._rival([(1.0, 20.0), (1.01, 21.0)], lambda p: p[1], lambda p: p[0]) is None


def test_rival_shows_up_as_note_on_recommended_full_candidate(monkeypatch):
    """兩條厚度路線 MSE 相近時，建議的候選要帶多重解警告（UI 顯示 note）"""
    start, d, _ = _sim(50.0, SI)
    real = af._rival

    def fake_rival(paths, thk_of, mse_of, **kw):
        return real(paths, thk_of, mse_of, **kw) or {'thickness': 25.0, 'mse': 1.0, 'gap': 0.03}
    monkeypatch.setattr(af, '_rival', fake_rival)
    out = staged_autofit(start, d, None, kind='simple', n_lorentz=3, opts={'thickness_guess': 50})
    best = out['candidates'][0]
    assert best.get('rival') and '多重解' in best.get('note', '')


# ---- 多餘振盪器 ------------------------------------------------------------

@pytest.mark.parametrize('thk,sub,with_T', [(50.0, SI, False), (20.0, SAPPHIRE, True)])
def test_quick_prunes_redundant_oscillator(thk, sub, with_T):
    """舊版沒填厚度時留 3 個振盪器（相關 1.000）；真實模型只有 Drude + 1 Lorentz"""
    start, d, T = _sim(thk, sub, with_T)
    out = quick_autofit(start, d, T, material='metal')
    best = out['candidates'][0]
    assert best['thickness'] == pytest.approx(thk, abs=0.5)
    assert len(best['oscillators']) == 2
    assert best['max_corr'] < 0.995
    base = [c for c in out['candidates'] if '基本模型' in c['label']][0]
    assert base.get('pruned') and any('多餘' in r for r in base['reasons'])


def test_full_metal_prunes_redundant_oscillator():
    start, d, T = _sim(100.0, SAPPHIRE, True)
    best = staged_autofit(start, d, T, kind='metal', n_lorentz=3)['candidates'][0]
    assert len(best['oscillators']) == 2 and best['max_corr'] < 0.995
    assert '多餘' in best.get('note', '')


class _R:
    def __init__(self, mse, n_param, n_data=1000):
        self.mse, self.n_param, self.n_data = mse, n_param, n_data


def test_prune_oscillators_rules():
    lor = lambda en: {'type': 'lorentz', 'amp': 1.0, 'en': en, 'br': 1.0}   # noqa: E731
    oscs = [{'type': 'drude', 'amp': 30.0, 'br': 1.0}, lor(2.0), lor(5.0)]
    say = lambda s: None   # noqa: E731
    drop = lambda st, j: [o for i, o in enumerate(st) if i != j]   # noqa: E731

    # 拿掉 5 eV 的 Lorentz：MSE 幾乎不變 → 拿掉；拿掉 2 eV 的：MSE 大增 → 留下；Drude 從不試
    tried = []

    def refit(st):
        tried.append(tuple(o.get('en') for o in st))
        has2 = any(o.get('en') == 2.0 for o in st)
        return _R(1.004 if has2 else 3.0, 2 + 3 * (len(st) - 1)), st
    r, st, removed = af._prune_oscillators(_R(1.0, 11), oscs, lambda s: s, drop, refit,
                                           lambda rr: 0.999, say, 't')
    assert [o.get('en') for o in st] == [None, 2.0] and removed == ['Lorentz @ 5.00 eV']
    assert all(None in t for t in tried)          # 每次重擬都保留 Drude

    # 相關不高、也沒有振幅 0 的振盪器 → 不試
    r2, st2, removed2 = af._prune_oscillators(_R(1.0, 11), oscs, lambda s: s, drop,
                                              lambda s: pytest.fail('不該重擬'), lambda rr: 0.9, say, 't')
    assert st2 == oscs and removed2 == []

    # 拿掉後 MSE 變差超過 1% 且 AIC 變差 → 不拿
    r3, st3, removed3 = af._prune_oscillators(_R(1.0, 11), oscs, lambda s: s, drop,
                                              lambda s: (_R(1.2, 8), s), lambda rr: 0.999, say, 't')
    assert st3 == oscs and removed3 == []
