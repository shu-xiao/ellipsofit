"""
多樣品聯合擬合（WVASE Multi-Sample Analysis，Vol2 p.11-21 參數耦合）

每個樣品有自己的 config（膜層、資料、model_options），參數名稱加上樣品前綴
`S{k}__`（例如 S1__L1__thickness）。樣品之間用耦合把參數綁在一起：

    couplings:
      - {param: S1__L1__oscillators_0__amp, to: S0__L1__oscillators_0__amp}          # 共用（比例 1）
      - {param: S1__L1__thickness, to: S0__L1__thickness, mode: ratio, value: 0.75}  # 固定比例
      - {param: S1__MO__angle_offset, to: S0__MO__angle_offset, mode: offset, value: 0.1}

對應 WVASE Edit Fit Parameters 的 constant ratio / constant offset 耦合。被耦合的參數不再是
獨立擬合參數。所有樣品的資料一起算一個 MSE（N 為全部資料點，M 為獨立參數數）。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import lmfit
import numpy as np

from .fitter import (Fitter, FitResult, _combine_rt_residuals,
                     _combine_stat_parts, check_active_bounds, check_material_warnings,
                     check_tauc_lorentz_bounds, fix_param_at, statistical_errors)
from .wvase_fit import WVASE_FIT_DEFAULTS, adaptive_jacobian, numerical_jacobian, wvase_statistics


@dataclass
class MultiFitResult:
    success: bool
    message: str
    mse: float
    mse0: float
    n_param: int
    n_iter: int
    params: dict
    params_fom90: Optional[dict]
    correlation: Optional[np.ndarray]
    corr_names: Optional[list]
    samples: list = field(default_factory=list)    # 每個樣品一個 FitResult（mse 為該樣品自己的 MSE）
    sample_names: list = field(default_factory=list)
    couplings: list = field(default_factory=list)
    global_results: Optional[list] = None
    global_alternatives: list = field(default_factory=list)
    engine: str = 'lmfit'
    stop_reason: str = ''
    mse_start: float = float('nan')                # 起始參數的聯合 MSE（與 mse 同定義）
    params_stat90: Optional[dict] = None           # 統計誤差（90%），見 fitter.statistical_errors
    params_stat90_ar1: Optional[dict] = None       # 同上加 AR(1) 殘差自相關修正（非 WVASE 定義）
    params_stat90_hc3: Optional[dict] = None       # 同上，HC3 逐點變異數（非 WVASE 定義）
    params_undetermined: list = field(default_factory=list)  # 資料無法決定的參數（誤差為 NaN）
    warnings: list = field(default_factory=list)   # 停在上下限、材料範圍、未收斂等診斷警告（同單樣品 FitResult）


def _prefix(k: int) -> str:
    return f'S{k}__'


class MultiFitter(Fitter):
    """多樣品聯合擬合

    samples : [{'name': ..., 'config': ..., 'data': EllipsometryData, 'T_data': ...}, ...]
    couplings : 見模組說明
    fit_cfg : 聯合擬合的 fit 設定（engine、max_iter、global、convergence…）；
              預設用第一個樣品 config['fit']。每個樣品自己的 weighting 仍各自生效。
    """

    def __init__(self, samples: list, couplings: Optional[list] = None,
                 fit_cfg: Optional[dict] = None):
        if not samples:
            raise ValueError('至少需要一個樣品')
        self.fitters = [Fitter(s['config'], s['data'], s.get('T_data')) for s in samples]
        self.sample_names = [s.get('name', f'S{k}') for k, s in enumerate(samples)]
        for f in self.fitters:
            if f.target != 'both':
                raise ValueError('多樣品聯合擬合只支援 target=both')
        fit_cfg = dict(fit_cfg if fit_cfg is not None else samples[0]['config'].get('fit', {}))
        self.config = {'fit': fit_cfg}
        self.target = 'both'
        self.method = fit_cfg.get('method', 'leastsq')
        self.loss = fit_cfg.get('loss', 'linear')
        self.max_iter = fit_cfg.get('max_iter', 35)
        self.engine = fit_cfg.get('engine', 'lmfit')
        self.de_workers = fit_cfg.get('de_workers', 1)
        self.two_stage = fit_cfg.get('two_stage', False)
        conv = dict(WVASE_FIT_DEFAULTS)
        conv.update(fit_cfg.get('convergence', {}) or {})
        conv['max_iter'] = self.max_iter
        self.convergence = conv
        g = fit_cfg.get('global')
        if g is None and self.two_stage:
            g = {'method': 'de'}
        if g is True:
            g = {}
        self.global_cfg = None if (g is None or g is False) else {
            'method': g.get('method', 'grid'), 'guesses': g.get('guesses', 1),
            'default_guesses': g.get('default_guesses', 1), 'n_random': g.get('n_random', 50),
            'iterations': g.get('iterations', 5), 'seed': g.get('seed', 42),
            'top_k': g.get('top_k', 3), 'de_generations': g.get('de_generations', 40),
            'de_popsize': g.get('de_popsize', 15)}

        # 合併參數
        self.params = lmfit.Parameters()
        for k, f in enumerate(self.fitters):
            for n, p in f.params.items():
                self.params.add(_prefix(k) + n, value=p.value, min=p.min, max=p.max,
                                vary=p.vary)
        self.couplings = list(couplings or [])
        for c in self.couplings:
            self._apply_coupling(c)
        # 預先配置每個子樣品的參數緩衝區，避免每次殘差評估都 deepcopy Parameters + asteval
        self._sub_param_bufs = []
        for k, f in enumerate(self.fitters):
            sub = f.params.copy()
            pre = _prefix(k)
            pairs = []
            for n, p in sub.items():
                p.min = -np.inf
                p.max = np.inf
                pairs.append((p, pre + n))
            self._sub_param_bufs.append((sub, pairs))

    # ---------- 耦合 ----------

    def _apply_coupling(self, c: dict):
        par, to = c['param'], c['to']
        for n in (par, to):
            if n not in self.params:
                raise KeyError(f'耦合參數 {n} 不存在（可用：{list(self.params)}）')
        if par == to:
            raise ValueError(f'參數不能耦合到自己：{par}')
        if self.params[to].expr:
            raise ValueError(f'{to} 本身已被耦合，請耦合到它的來源參數')
        mode = c.get('mode', 'ratio')
        val = float(c.get('value', 1.0 if mode == 'ratio' else 0.0))
        if mode == 'ratio':
            expr = f'{to} * {val!r}'
        elif mode == 'offset':
            expr = f'{to} + {val!r}'
        else:
            raise ValueError(f'未知耦合模式 {mode}（ratio / offset）')
        p = self.params[par]
        # 耦合後的值可能超出原本邊界，放寬避免 lmfit 夾住
        p.set(expr=expr, min=-np.inf, max=np.inf)

    # ---------- 子樣品參數 ----------

    def _sub_params(self, k: int, params):
        sub, pairs = self._sub_param_bufs[k]
        for p, m_name in pairs:
            p._val = float(params[m_name].value)
        return sub

    def _residual_both(self, params):
        rE, rT, nE, pen = [], [], 0, []
        for k, f in enumerate(self.fitters):
            e, t = f._residual_both_parts(self._sub_params(k, params))
            rE.append(e)
            nE += f._n_E_points(e)
            if t is not None and t.size > 0:
                rT.append(t)
            pen.append(f._tolo_penalty(f._n_E_points(e)))   # 各樣品 TOLO 被動性罰項
        r = _combine_rt_residuals(
            np.concatenate(rE),
            np.concatenate(rT) if rT else None,
            len(self._vary_names(params)),
            n_E=nE, split_m=True,
        )
        pen = [p for p in pen if p is not None]
        return np.concatenate([r] + pen) if pen else r

    def _stat_parts_raw(self, params):
        """統計誤差用：各樣品的 (u_E, a_E, u_T, a_T) 串接（聯合擬合的 dof 由 _combine_stat_parts 處理）"""
        uE, aE, uT, aT = [], [], [], []
        sizes = []
        for k, f in enumerate(self.fitters):
            e, ae, t, at = f._stat_parts_raw(self._sub_params(k, params))
            uE.append(e)
            aE.append(ae)
            sizes.append((int(e.size), 0 if t is None else int(t.size)))
            if t is not None and t.size > 0:
                uT.append(t)
                aT.append(at)
        self._sub_stat_sizes = sizes
        return (np.concatenate(uE), np.concatenate(aE),
                np.concatenate(uT) if uT else None, np.concatenate(aT) if aT else None)

    def _joint_stat_series(self, n_E: int, n_T: int):
        """各樣品 _stat_series 串接（序列編號加位移，樣品間不相連）；任一樣品對不上就回 (None, None)"""
        sizes = getattr(self, '_sub_stat_sizes', None)
        if not sizes or len(sizes) != len(self.fitters):
            return None, None
        sE, kE, sT, kT = [], [], [], []
        off = 0
        for f, (nE_k, nT_k) in zip(self.fitters, sizes):
            lay = f._stat_series(nE_k, nT_k)
            if lay is None:
                return None, None
            sE.append(lay[0] + off)
            kE.append(lay[1])
            sT.append(lay[2] + off)
            kT.append(lay[3])
            off += 4 * f.data.psi.shape[1] + 1
        series = np.concatenate(sE + sT)
        order = np.concatenate(kE + kT)
        if series.size != n_E + n_T:
            return None, None
        return series, order

    def _joint_var_groups(self, n_E: int, n_T: int):
        """stat90 的雜訊變異數分組：樣品 k 的 Ψ/Δ/%Depol/T 為 4k + {0,1,2,3}（順序同 u_E、u_T）"""
        sizes = getattr(self, '_sub_stat_sizes', None)
        if not sizes or len(sizes) != len(self.fitters):
            return None
        gE, gT = [], []
        for k, (f, (nE_k, nT_k)) in enumerate(zip(self.fitters, sizes)):
            g = f._stat_var_groups(nE_k, nT_k)
            if g is None:
                return None
            gE.append(g[:nE_k] + 4 * k)
            gT.append(g[nE_k:] + 4 * k)
        out = np.concatenate(gE + gT)
        return out if out.size == n_E + n_T else None

    def _wvase_stat_residual(self, params):
        rE, rT = [], []
        for k, f in enumerate(self.fitters):
            _, res = f._forward(self._sub_params(k, params))
            e, t = f._wvase_residual_parts(res.psi, res.delta, res.T, res.depol)
            rE.append(e)
            if t is not None and t.size > 0:
                rT.append(t)
        return _combine_rt_residuals(
            np.concatenate(rE),
            np.concatenate(rT) if rT else None,
            len(self._vary_names(params)),
        )

    def _eval_global_mse(self, p_fit, residual_fn, n_vary: int) -> float:
        """覆寫 Fitter._eval_global_mse：多樣品擬合使用 _joint_mse，避免呼叫單樣品 _forward。"""
        if residual_fn == self._residual_both:
            return self._joint_mse(p_fit, n_vary)
        r = residual_fn(p_fit)
        if not np.all(np.isfinite(r)):
            return float('nan')
        return float(np.sqrt(np.sum(r ** 2) / max(r.size - n_vary, 1)))

    def _joint_mse(self, params, nvarys):
        rE, rT = [], []
        for k, f in enumerate(self.fitters):
            _, res = f._forward(self._sub_params(k, params))
            e, t = f._wvase_residual_parts(res.psi, res.delta, res.T, res.depol)
            rE.append(e)
            if t is not None and t.size > 0:
                rT.append(t)
        rE = np.concatenate(rE)
        mse2 = np.sum(rE ** 2) / max(rE.size - nvarys, 1)
        if rT:
            rT = np.concatenate(rT)
            mse2 += np.sum(rT ** 2) / max(rT.size - nvarys, 1)
        return float(np.sqrt(mse2))

    # ---------- 主流程 ----------

    def fit(self, verbose: bool = True, abort_check=None, compute_stats: bool = True) -> MultiFitResult:
        residual_fn = self._residual_both
        params_init = self.params
        global_results = None
        mse_start = self._joint_mse(params_init, len(self._vary_names(params_init)))
        user_bounds = {n: (p.min, p.max) for n, p in params_init.items()}
        if self.global_cfg is not None or self.method == 'differential_evolution':
            params_init = self._auto_finite_bounds(params_init.copy(), verbose=verbose)
        self.global_alternatives = []
        if self.global_cfg is not None:
            params_init, global_results = self._global_search(
                residual_fn, params_init, abort_check, verbose)
            # 自動補的 bounds 只供全域搜索用；最後的局部 LM 還原使用者原本的 bounds
            if self.method != 'differential_evolution':
                params_init = params_init.copy()
                for n, (lo0, hi0) in user_bounds.items():
                    if n in params_init:
                        params_init[n].min, params_init[n].max = lo0, hi0
                        params_init[n].value = min(max(params_init[n].value, lo0), hi0)
        params_fit, info = self._local_fit(residual_fn, params_init, self.max_iter,
                                           abort_check, verbose)
        names = self._vary_names(params_fit)
        mse = self._joint_mse(params_fit, len(names))
        mse0 = self._joint_mse(params_fit, 0)

        fom = corr = stat = stat_ar1 = stat_hc3 = None
        undetermined = []
        if compute_stats and names:
            nv = len(names)
            u_E0, a_E, u_T0, a_T = self._stat_parts_raw(params_fit)
            u0, a, group = _combine_stat_parts(u_E0, a_E, u_T0, a_T, nv)

            def u_of(p):
                return _combine_stat_parts(*self._stat_parts_raw(p), nv)[0]

            x = np.array([params_fit[n].value for n in names], dtype=float)
            lo = np.array([params_fit[n].min for n in names], dtype=float)
            hi = np.array([params_fit[n].max for n in names], dtype=float)
            deriv_inc = self.convergence['derivative_increment']
            fun_u = self._params_fun(params_fit, names, u_of)
            J_u, _ = numerical_jacobian(fun_u, x, u0, lo, hi, deriv_inc)
            if u_T0 is None or u_T0.size == 0:
                J_wvase = J_u
            else:
                dof_E = max(u_E0.size - nv, 1)
                dof_T = max(u_T0.size - nv, 1)
                dof_tot = max(u_E0.size + u_T0.size - nv, 1)
                t_weights = []
                for f in self.fitters:
                    if f._T_has_ok:
                        n_tk = int(np.sum(f._T_ok))
                        t_w = np.broadcast_to(f._T_stat_scale * f._sigma_T_eff(f._T_ok), (n_tk,))
                        t_weights.append(t_w)
                w_scale = np.concatenate([
                    np.full(u_E0.size, np.sqrt(dof_tot / dof_E)),
                    np.concatenate(t_weights) * np.sqrt(dof_tot / dof_T),
                ])
                J_wvase = w_scale[:, None] * J_u
            st = wvase_statistics(None, x, lo, hi, mse, deriv_inc, J=J_wvase)
            fom = dict(zip(names, st['fom90']))
            corr = st['correlation']
            series, order = self._joint_stat_series(u_E0.size, 0 if u_T0 is None else u_T0.size)
            vg = self._joint_var_groups(u_E0.size, 0 if u_T0 is None else u_T0.size)
            if vg is not None and vg.size == u0.size:
                group = vg                     # 樣品 × {Ψ, Δ, %Depol, T} 各自估雜訊
            J_acc, _ = adaptive_jacobian(fun_u, x, u0, lo, hi, h0=deriv_inc)   # stat90 用準確 J
            se = statistical_errors(None, x, lo, hi, a, group, nv, deriv_inc, u0=u0, J=J_acc,
                                    series=series, order=order)
            stat = dict(zip(names, se['stat90']))
            if 'stat90_ar1' in se:
                stat_ar1 = dict(zip(names, se['stat90_ar1']))
            if 'stat90_hc3' in se:
                stat_hc3 = dict(zip(names, se['stat90_hc3']))
            und = np.asarray(st['undetermined']) | np.asarray(se['undetermined'])
            undetermined = [n for n, u in zip(names, und) if u]

        samples = []
        for k, f in enumerate(self.fitters):
            sub = self._sub_params(k, params_fit)
            layers, res = f._forward(sub, fresh_layers=True)
            nv_k = sum(1 for n in names if n.startswith(_prefix(k)))
            n_t = int(np.sum(np.isfinite(f.T_data.T))) if f.T_data is not None else 0
            n_dep = (int(np.sum(np.isfinite(f.data.depol)))
                     if f.use_depol and res.depol is not None and f.data.depol is not None
                     else 0)
            samples.append(FitResult(
                success=bool(info['success']), message=info['message'],
                mse=f._compute_wvase_mse(res.psi, res.delta, res.T, nv_k, res.depol),
                chi_square=float('nan'),
                n_data=int(np.sum(f._psi_ok) + np.sum(f._del_ok)) + n_t + n_dep,
                n_param=nv_k, n_iter=info['n_iter'],
                params={n: sub[n].value for n in sub},
                params_stderr={n: None for n in sub},
                layers=layers, wavelength=f.data.wavelength, angles=f.data.angles,
                psi_meas=f.data.psi, delta_meas=f.data.delta,
                T_meas=f.T_data.T if f.T_data else None,
                psi_fit=res.psi, delta_fit=res.delta, T_fit=res.T, target='both',
                mse0=f._compute_wvase_mse(res.psi, res.delta, res.T, 0, res.depol),
                params_fom90={n[len(_prefix(k)):]: v for n, v in (fom or {}).items()
                              if n.startswith(_prefix(k))} or None,
                params_stat90={n[len(_prefix(k)):]: v for n, v in (stat or {}).items()
                               if n.startswith(_prefix(k))} or None,
                params_stat90_ar1={n[len(_prefix(k)):]: v for n, v in (stat_ar1 or {}).items()
                                   if n.startswith(_prefix(k))} or None,
                params_stat90_hc3={n[len(_prefix(k)):]: v for n, v in (stat_hc3 or {}).items()
                                   if n.startswith(_prefix(k))} or None,
                params_undetermined=[n[len(_prefix(k)):] for n in undetermined
                                     if n.startswith(_prefix(k))],
                engine=self.engine, stop_reason=info['reason'],
                depol_fit=(100.0 * res.depol) if res.depol is not None else None,
                depol_meas=getattr(f.data, 'depol', None),
            ))

        warnings = check_active_bounds(params_fit)
        for s in samples:            # 共用的光學常數每個樣品都會有同一句，只留一次
            for w in check_tauc_lorentz_bounds(s.layers) + check_material_warnings(s.layers, s.wavelength):
                if w not in warnings:
                    warnings.append(w)
        if info.get('reason') == 'max_iter':
            warnings.append(f'擬合達到最大迭代次數（{self.max_iter}）才停止，可能尚未收斂；'
                            '請增加 LM 迭代次數或檢查起始值')

        if verbose:
            print(f'\n=== 多樣品聯合擬合（{len(self.fitters)} 個樣品）===')
            print(f'  MSE = {mse:.4g}   MSE0 = {mse0:.4g}   獨立參數 {len(names)} 個')
            for n in names:
                f9 = f'± {fom[n]:.4g}' if fom else ''
                print(f'    {n:<44} = {params_fit[n].value:.5g} {f9}')

        return MultiFitResult(
            success=bool(info['success']), message=info['message'], mse=mse, mse0=mse0,
            mse_start=mse_start,
            n_param=len(names), n_iter=info['n_iter'],
            params={n: p.value for n, p in params_fit.items()},
            params_fom90=fom, params_stat90=stat, params_stat90_ar1=stat_ar1,
            params_stat90_hc3=stat_hc3,
            params_undetermined=undetermined, correlation=corr, corr_names=names if corr is not None else None,
            samples=samples, sample_names=self.sample_names, couplings=self.couplings,
            global_results=global_results, global_alternatives=list(self.global_alternatives),
            engine=self.engine, stop_reason=info['reason'], warnings=warnings)

    def uniqueness_fit(self, param: str, values, max_iter: int = 20,
                       base_params=None, verbose: bool = False,
                       compute_stats: bool = True) -> list:
        """多樣品聯合擬合的 Uniqueness Fit：固定 param 後重新擬合其餘參數"""
        base = self.params.copy()
        if base_params is not None:
            for k, v in base_params.items():
                if k in base:
                    base[k].value = float(v)
        if param not in base:
            raise KeyError(f'找不到參數 {param}（可用：{self._vary_names(base)}）')
        rows = []
        has_expr = any(q.expr for q in base.values())
        for v in values:
            p0 = base.copy()
            fix_param_at(p0[param], v)
            if has_expr:
                p0.update_constraints()
            p_fit, _ = self._local_fit(self._residual_both, p0, max_iter, None, False)
            names = self._vary_names(p_fit)
            mse = self._joint_mse(p_fit, len(names))
            mse0 = self._joint_mse(p_fit, 0)
            fom = None
            if compute_stats and names:
                x = np.array([p_fit[n].value for n in names])
                st = wvase_statistics(
                    self._params_fun(p_fit, names, self._wvase_stat_residual),
                    x, [p_fit[n].min for n in names], [p_fit[n].max for n in names], mse,
                    self.convergence['derivative_increment'])
                fom = dict(zip(names, st['fom90']))
            rows.append({'value': float(v), 'mse': mse, 'mse0': mse0,
                         'params': {n: p_fit[n].value for n in p_fit}, 'fom90': fom})
            if verbose:
                print(f'  {param} = {v:.5g}: MSE {mse:.4g}  MSE0 {mse0:.4g}')
        m0 = min(r['mse0'] for r in rows) if rows else 1.0
        for r in rows:
            r['mse0rel'] = (r['mse0'] / m0 if m0 > 0
                            else (1.0 if r['mse0'] == 0 else np.inf))
        return rows
