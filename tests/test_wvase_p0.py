"""WVASE 對照的 P0：.dat 單位行換算、Ψ/Δ 分檔靠 header 分辨、由簡入繁 Auto fit、Quick 直接擬合"""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ellipsometry.core.autofit import quick_spec, staged_autofit  # noqa: E402
from ellipsometry.core.generate import generate_data  # noqa: E402
from ellipsometry.core.io import (classify_psi_delta, read_reflection, read_reflection_files,  # noqa: E402
                                  to_nm, wvase_unit)

DEMO = ROOT / 'webapp' / 'demo_R.dat'


def _with_unit(tmp_path, unit, conv):
    lines = DEMO.read_text().splitlines()
    body = []
    for l in lines[4:]:
        p = l.split()
        if p:
            p[0] = f'{conv(float(p[0])):.9g}'
            body.append('\t'.join(p))
    f = tmp_path / f'demo_{unit}.dat'
    f.write_text('\n'.join(lines[:3] + [unit] + body) + '\n')
    return f


@pytest.mark.parametrize('unit,conv', [('eV', lambda nm: 1239.841984 / nm), ('A', lambda nm: nm * 10),
                                       ('um', lambda nm: nm / 1000), ('cm-1', lambda nm: 1e7 / nm)])
def test_unit_line_converted_to_nm(tmp_path, unit, conv):
    ref = read_reflection(DEMO)
    d = read_reflection(_with_unit(tmp_path, unit, conv))
    order = np.argsort(d.wavelength)
    assert np.allclose(np.sort(d.wavelength), np.sort(ref.wavelength), rtol=1e-6)
    assert np.allclose(d.delta[order], ref.delta[np.argsort(ref.wavelength)], atol=1e-6)


def test_unknown_unit_is_a_plain_error(tmp_path):
    with pytest.raises(ValueError, match='單位'):
        read_reflection(_with_unit(tmp_path, 'furlong', lambda nm: nm))
    assert wvase_unit(['VASEmethod[x]', 'Original[x]', 'nm']) == 'nm'
    assert to_nm(np.array([1.0]), 'ev')[0] == pytest.approx(1239.841984)


def test_split_files_classified_by_header(tmp_path):
    rows = [l.split() for l in DEMO.read_text().splitlines()[4:] if l.split() and float(l.split()[1]) == 70]
    a = tmp_path / 'sampleA_70.dat'
    b = tmp_path / 'sampleB_70.dat'
    a.write_text('nm\tPsi_70\n' + ''.join(f'{r[0]}\t{r[2]}\n' for r in rows))
    b.write_text('% wavelength  Delta_70 (deg)\n' + ''.join(f'{r[0]}\t{r[3]}\n' for r in rows))
    assert classify_psi_delta(a.name, a.read_text()) == 'psi'
    assert classify_psi_delta(b.name, b.read_text()) == 'delta'
    assert classify_psi_delta('x_70.dat', '300 33\n') is None
    d = read_reflection_files([str(a), str(b)])
    assert len(d.wavelength) == len(rows)
    with pytest.raises(ValueError, match='header'):
        (tmp_path / 'c_70.dat').write_text(''.join(f'{r[0]}\t{r[2]}\n' for r in rows))
        read_reflection_files([str(tmp_path / 'c_70.dat'), str(b)])


def test_staged_simple_recovers_drude_lorentz_without_cauchy():
    """吸收膜（NbTiN 類）：由簡入繁從 e1 + Drude 起，自己加一個 Lorentz 找回答案"""
    air = {'name': 'air', 'material': 'air', 'thickness': 'infinite'}
    sub = {'name': 'sub', 'material': 'Al2O3', 'thickness': 5e5, 'coherent': False}
    film = quick_spec({'e1': 2.5, 'oscs': [{'type': 'drude', 'amp': 40.0, 'br': 0.4},
                       {'type': 'lorentz', 'amp': 4.0, 'en': 3.2, 'br': 1.8}], 'pole': None}, fit=False)
    truth = {'layers': [air, {'name': 'film', 'material': film, 'thickness': 18.0, 'coherent': True}, sub],
             'fit': {'target': 'both'}}
    d, T = generate_data(truth, np.arange(300, 1701, 10.0), [65, 70, 75], noise_psi=0.02,
                         noise_delta=0.05, noise_T=0.001, include_T=True, seed=1)
    start = {**truth, 'layers': [air, {'name': 'film', 'material': 'air', 'thickness': 10}, sub]}
    out = staged_autofit(start, d, T, film_index=1, kind='simple', n_lorentz=3)
    labels = [s['label'] for s in out['steps']]
    assert 'Drude' in labels[0] and 'Cauchy' not in ' '.join(labels)
    best = out['candidates'][0]
    assert best.get('recommended')
    assert best['thickness'] == pytest.approx(18.0, abs=0.5)
    assert best['mse'] < 2.0
    lor = [o for o in best['oscillators'] if o['type'] == 'lorentz']
    assert len(lor) == 1 and lor[0]['en'] == pytest.approx(3.2, abs=0.1)
    assert any(o['type'] == 'drude' for o in best['oscillators'])


def test_full_mode_optional_steps_are_faster_and_still_find_answer():
    """Full 模式關掉慢的步驟：厚度起點變少、逐點 n,k 只取部分波長，仍找回 18 nm + 1 個 Lorentz"""
    from ellipsometry.core.autofit import _thk_grid, point_by_point, FULL_DEFAULTS
    g = [3, 6, 10, 15, 20, 30, 45, 70, 100, 150, 220, 320, 450]
    assert _thk_grid(g, FULL_DEFAULTS) == g
    assert len(_thk_grid(g, {'scan': False})) == 5
    assert _thk_grid(g, {'thickness_guess': 20}) == [12.0, 20.0, 32.0]
    air = {'name': 'air', 'material': 'air', 'thickness': 'infinite'}
    sub = {'name': 'sub', 'material': 'Al2O3', 'thickness': 5e5, 'coherent': False}
    film = quick_spec({'e1': 2.5, 'oscs': [{'type': 'drude', 'amp': 40.0, 'br': 0.4},
                       {'type': 'lorentz', 'amp': 4.0, 'en': 3.2, 'br': 1.8}], 'pole': None}, fit=False)
    truth = {'layers': [air, {'name': 'film', 'material': film, 'thickness': 18.0, 'coherent': True}, sub],
             'fit': {'target': 'both'}}
    d, T = generate_data(truth, np.arange(300, 1701, 10.0), [65, 70, 75], noise_psi=0.02,
                         noise_delta=0.05, noise_T=0.001, include_T=True, seed=1)
    n, k, ok = point_by_point(truth, 1, d, None, 18.0, lambda w: (2.0, 2.0), max_points=20)
    assert ok.sum() == 20
    start = {**truth, 'layers': [air, {'name': 'film', 'material': 'air', 'thickness': 10}, sub]}
    out = staged_autofit(start, d, T, film_index=1, kind='simple', n_lorentz=3,
                         opts={'thickness_guess': 20, 'extras': False})
    best = out['candidates'][0]
    assert best['thickness'] == pytest.approx(18.0, abs=0.5)
    assert sum(o['type'] == 'lorentz' for o in best['oscillators']) == 1
