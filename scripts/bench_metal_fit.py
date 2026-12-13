"""Phase 2 可重複效能基準腳本（金屬膜 point_by_point、Fitter 熱迴圈、thickness_scan、Auto fit）

用法：
    python scripts/bench_metal_fit.py
    python scripts/bench_metal_fit.py --json results/bench_before.json
    python scripts/bench_metal_fit.py --r-file path/to/r.dat --t-file path/to/t.dat --substrate Al2O3

不依賴任何私有資料；預設使用公開合成金屬膜資料與 webapp/demo_R.dat + demo_T.dat。
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'webapp'))

from ellipsometry.core.advanced import thickness_scan  # noqa: E402
from ellipsometry.core.autofit import (  # noqa: E402
    point_by_point,
    quick_autofit,
    quick_spec,
    staged_autofit,
)
from ellipsometry.core.dispersion import create_dispersion  # noqa: E402
from ellipsometry.core.fitter import Fitter  # noqa: E402
from ellipsometry.core.generate import generate_data  # noqa: E402
from ellipsometry.core.io import read_reflection, read_transmission  # noqa: E402

AIR = {'name': 'air', 'material': 'air', 'thickness': 'infinite'}
SUB_AL2O3 = {'name': 'sub', 'material': 'Al2O3', 'thickness': 5e5, 'coherent': False}

METAL_REP = {
    'e1': 2.5,
    'oscs': [
        {'type': 'drude', 'amp': 40.0, 'br': 0.4},
        {'type': 'lorentz', 'amp': 4.0, 'en': 3.2, 'br': 1.8},
        {'type': 'lorentz', 'amp': 3.0, 'en': 5.8, 'br': 2.5},
    ],
    'pole': None,
}


def _metal_truth(thk: float = 18.0) -> dict:
    return {
        'layers': [
            AIR,
            {
                'name': 'film',
                'material': quick_spec(METAL_REP, fit=False),
                'thickness': thk,
                'coherent': True,
            },
            SUB_AL2O3,
        ],
        'fit': {'target': 'both', 'engine': 'wvase', 'max_iter': 40},
    }


def bench_point_by_point(n_points_list=(40, 171, 300)) -> dict:
    truth = _metal_truth(18.0)
    true_mat = create_dispersion(truth['layers'][1]['material'])
    out = {}
    for npts in n_points_list:
        wl = np.linspace(300.0, 2000.0, npts)
        d, _ = generate_data(
            truth, wl, [65.0, 70.0, 75.0],
            noise_psi=0.02, noise_delta=0.05, include_T=False, seed=42,
        )
        nk_true = true_mat.n_complex(wl)
        t0 = time.perf_counter()
        n_est, k_est, ok = point_by_point(
            truth, 1, d, None, 18.0,
            lambda w: (float(np.real(true_mat.n_complex(np.array([w]))[0])),
                       float(np.imag(true_mat.n_complex(np.array([w]))[0]))),
        )
        dt = time.perf_counter() - t0
        dn = np.abs(n_est[ok] - nk_true.real[ok])
        dk = np.abs(k_est[ok] - nk_true.imag[ok])
        out[str(npts)] = {
            'elapsed_s': round(dt, 4),
            'n_ok': int(ok.sum()),
            'n_total': int(npts),
            'median_dn': float(np.median(dn)) if dn.size else float('nan'),
            'median_dk': float(np.median(dk)) if dk.size else float('nan'),
            'max_dn': float(np.max(dn)) if dn.size else float('nan'),
            'max_dk': float(np.max(dk)) if dk.size else float('nan'),
        }
    return out


def bench_fitter_hot_loop(repeats: int = 5) -> dict:
    truth = _metal_truth(18.0)
    wl = np.linspace(300.0, 2000.0, 171)
    d, T = generate_data(
        truth, wl, [65.0, 70.0, 75.0],
        noise_psi=0.02, noise_delta=0.05, noise_T=0.001, include_T=True, seed=7,
    )
    init_rep = {
        'e1': 2.0,
        'oscs': [
            {'type': 'drude', 'amp': 32.0, 'br': 0.55},
            {'type': 'lorentz', 'amp': 3.0, 'en': 3.0, 'br': 2.2},
            {'type': 'lorentz', 'amp': 2.2, 'en': 5.4, 'br': 2.0},
        ],
        'pole': None,
    }
    cfg = {
        'layers': [
            AIR,
            {
                'name': 'film',
                'material': quick_spec(init_rep, fit=True),
                'thickness': 22.0,
                'coherent': True,
                'fit_thickness': True,
                'thickness_bounds': [1.0, 200.0],
            },
            SUB_AL2O3,
        ],
        'fit': {'target': 'both', 'engine': 'wvase', 'max_iter': 40},
    }
    times = []
    last = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        f = Fitter(copy.deepcopy(cfg), d, T)
        last = f.fit(verbose=False)
        times.append(time.perf_counter() - t0)
    return {
        'median_s': round(float(np.median(times)), 4),
        'min_s': round(float(np.min(times)), 4),
        'times_s': [round(t, 4) for t in times],
        'mse': round(float(last.mse), 4),
        'thickness_nm': round(float(last.params['L1__thickness']), 4),
        'n_iter': int(last.n_iter),
    }


def bench_demo_auto_thickness() -> dict:
    import webapi
    webapi.load_reflection(str(ROOT / 'webapp' / 'demo_R.dat'))
    webapi.load_transmission(str(ROOT / 'webapp' / 'demo_T.dat'))
    cfg = {
        'model': {
            'layers': [
                AIR,
                {
                    'name': 'film',
                    'thickness': 0.0,
                    'coherent': True,
                    'fit_thickness': True,
                    'thickness_bounds': [0.5, 5000.0],
                    'material': {
                        'model': 'gen_osc',
                        'layer': {'e1_offset': 2.0, 'egap': 0.0, 'poles': {}},
                        'oscillators': [
                            {'type': 'drude', 'amp': 30.0, 'br': 0.5},
                            {'type': 'lorentz', 'amp': 3.0, 'en': 2.5, 'br': 1.5},
                            {'type': 'lorentz', 'amp': 3.0, 'en': 6.0, 'br': 3.0},
                        ],
                        'params': {
                            'e1_offset': 2.0,
                            'oscillators': [
                                {'amp': 30.0, 'br': 0.5},
                                {'amp': 3.0, 'en': 2.5, 'br': 1.5},
                                {'amp': 3.0, 'en': 6.0, 'br': 3.0},
                            ],
                        },
                        'fit': [
                            'e1_offset',
                            'oscillators[0].amp', 'oscillators[0].br',
                            'oscillators[1].amp', 'oscillators[1].en', 'oscillators[1].br',
                            'oscillators[2].amp', 'oscillators[2].en', 'oscillators[2].br',
                        ],
                        'bounds': {
                            'e1_offset': [-20.0, 50.0],
                            'oscillators[0].amp': [0.0, 1e4], 'oscillators[0].br': [0.01, 20.0],
                            'oscillators[1].amp': [0.0, 1e4], 'oscillators[1].en': [0.05, 30.0], 'oscillators[1].br': [0.01, 20.0],
                            'oscillators[2].amp': [0.0, 1e4], 'oscillators[2].en': [0.05, 30.0], 'oscillators[2].br': [0.01, 20.0],
                        },
                    },
                },
                SUB_AL2O3,
            ],
            'fit': {'target': 'both', 'engine': 'wvase', 'max_iter': 35},
        },
        'use_T': True,
        'wavelength_range': [300, 2000],
        'angles': [],
    }
    d, T = webapi._prepare(cfg)
    t0 = time.perf_counter()
    auto = webapi._auto_thickness(copy.deepcopy(cfg), d, T)
    dt_auto = time.perf_counter() - t0
    m = copy.deepcopy(cfg['model'])
    m['layers'][1]['thickness'] = auto[0][1]
    t1 = time.perf_counter()
    res = Fitter(m, d, T).fit(verbose=False)
    dt_fit = time.perf_counter() - t1
    return {
        'auto_thickness_s': round(dt_auto, 4),
        'final_fit_s': round(dt_fit, 4),
        'total_s': round(dt_auto + dt_fit, 4),
        'auto_thk_nm': round(float(auto[0][1]), 3),
        'final_thk_nm': round(float(res.params['L1__thickness']), 3),
        'mse': round(float(res.mse), 4),
    }


def bench_autofit_metal() -> dict:
    truth = _metal_truth(18.0)
    wl = np.arange(300.0, 1701.0, 10.0)
    d, T = generate_data(
        truth, wl, [65.0, 70.0, 75.0],
        noise_psi=0.02, noise_delta=0.05, noise_T=0.001, include_T=True, seed=1,
    )
    start = {
        **truth,
        'layers': [AIR, {'name': 'film', 'material': 'air', 'thickness': 10.0}, SUB_AL2O3],
    }

    t0 = time.perf_counter()
    q_out = quick_autofit(start, d, T, material='metal', thickness_guess=15.0)
    dt_q = time.perf_counter() - t0
    qb = q_out['candidates'][0]

    t1 = time.perf_counter()
    s_out = staged_autofit(start, d, T, film_index=1, kind='simple', n_lorentz=2)
    dt_s = time.perf_counter() - t1
    sb = s_out['candidates'][0]

    return {
        'quick': {
            'elapsed_s': round(dt_q, 4),
            'thickness_nm': round(float(qb['thickness']), 3),
            'mse': round(float(qb['mse']), 4),
        },
        'staged_simple': {
            'elapsed_s': round(dt_s, 4),
            'thickness_nm': round(float(sb['thickness']), 3),
            'mse': round(float(sb['mse']), 4),
        },
    }


def bench_custom_file(r_file: str, t_file: str | None, substrate: str, thk_guess: float) -> dict:
    d = read_reflection(r_file)
    T = read_transmission(t_file) if t_file else None
    sub = {'name': 'sub', 'material': substrate, 'thickness': 5e5, 'coherent': False}
    cfg = {
        'layers': [AIR, {'name': 'film', 'material': 'air', 'thickness': thk_guess, 'coherent': True}, sub],
        'fit': {'target': 'both', 'engine': 'wvase'},
    }
    t0 = time.perf_counter()
    n_est, k_est, ok = point_by_point(cfg, 1, d, None, thk_guess, lambda w: (2.0, 2.0))
    dt_pbp = time.perf_counter() - t0

    t1 = time.perf_counter()
    q_out = quick_autofit(cfg, d, T, material='metal', thickness_guess=thk_guess)
    dt_q = time.perf_counter() - t1
    qb = q_out['candidates'][0]
    return {
        'n_wavelength': int(d.n_wavelength),
        'n_angles': len(d.angles),
        'pbp_all_s': round(dt_pbp, 4),
        'pbp_ok': int(ok.sum()),
        'quick_s': round(dt_q, 4),
        'quick_thk_nm': round(float(qb['thickness']), 3),
        'quick_mse': round(float(qb['mse']), 4),
    }


def main():
    ap = argparse.ArgumentParser(description='ellipsofit Phase 2 效能基準')
    ap.add_argument('--json', dest='json_out', default='', help='將結果存成 JSON 檔')
    ap.add_argument('--r-file', default='', help='選用：額外量測自訂反射 .dat 檔')
    ap.add_argument('--t-file', default='', help='選用：對應穿透 .dat 檔')
    ap.add_argument('--substrate', default='Al2O3', help='自訂檔的基板材料')
    ap.add_argument('--thk-guess', type=float, default=15.0, help='自訂檔的大約厚度 (nm)')
    a = ap.parse_args()

    results = {}
    print('1) point_by_point (40 / 171 / 300 pts)...', flush=True)
    results['point_by_point'] = bench_point_by_point()
    print('   ', results['point_by_point'], flush=True)

    print('2) Fitter hot loop (171 pts, 3 AOI, R+T, 5 repeats)...', flush=True)
    results['fitter_hot_loop'] = bench_fitter_hot_loop()
    print('   ', results['fitter_hot_loop'], flush=True)

    print('3) Demo _auto_thickness + fit (PR #20 benchmark)...', flush=True)
    results['demo_auto_thickness'] = bench_demo_auto_thickness()
    print('   ', results['demo_auto_thickness'], flush=True)

    print('4) Quick & Full (simple) Auto fit (metal)...', flush=True)
    results['autofit_metal'] = bench_autofit_metal()
    print('   ', results['autofit_metal'], flush=True)

    if a.r_file:
        print(f'5) Custom file ({os.path.basename(a.r_file)})...', flush=True)
        results['custom'] = bench_custom_file(a.r_file, a.t_file or None, a.substrate, a.thk_guess)
        print('   ', results['custom'], flush=True)

    if a.json_out:
        out_path = Path(a.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding='utf-8')
        print(f'Saved to {out_path}')


if __name__ == '__main__':
    main()
