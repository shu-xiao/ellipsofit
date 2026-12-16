"""
WVASE Generate Data：用目前的模型產生模擬資料（可加雜訊），可寫成 WVASE 格式檔

    data, T = generate_data(config, wavelength, angles, noise_psi=0.01, noise_delta=0.05)
    write_wvase_data('sim_r.dat', data)

模型計算與擬合完全相同（含 model_options：背面光束、AOI offset、非理想效應），
並輸出 %Depolarization（include_depol=True）。
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .fitter import Fitter
from .io import EllipsometryData, TransmissionData


def generate_data(config: dict, wavelength, angles, *,
                  noise_psi: float = 0.0, noise_delta: float = 0.0,
                  noise_T: float = 0.0, noise_depol: float = 0.0,
                  include_T: bool = False, include_depol: bool = False,
                  sigma_psi: Optional[float] = None, sigma_delta: Optional[float] = None,
                  sigma_T: Optional[float] = None,
                  seed: Optional[int] = 0,
                  T_angle: float = 0.0, T_pol: str = 'u'):
    """回傳 (EllipsometryData, TransmissionData 或 None)

    T_angle / T_pol：模擬 T 的入射角（度）與偏振（'u' / 'p' / 's'）。
    noise_* 為高斯雜訊標準差（Ψ、Δ 為度，T 為 0–1，%Depol 為 %）。
    sigma_psi / sigma_delta 寫進資料的 σ 欄（預設 = 雜訊值，雜訊為 0 時用 0.01° / 0.05°）。
    """
    wl = np.asarray(wavelength, dtype=float)
    angles = [float(a) for a in angles]
    Nw, Na = wl.size, len(angles)
    dummy = EllipsometryData(wavelength=wl, angles=angles,
                             psi=np.zeros((Nw, Na)), delta=np.zeros((Nw, Na)))
    T_dummy = (TransmissionData(wavelength=wl, T=np.zeros(Nw), angle=float(T_angle),
                                polarization=T_pol) if include_T else None)
    f = Fitter(config, dummy, T_dummy)
    _, res = f._forward(f.params, compute_T=include_T)

    rng = np.random.default_rng(seed)
    psi = res.psi + (rng.normal(0, noise_psi, res.psi.shape) if noise_psi else 0)
    if noise_psi:
        psi = np.clip(psi, 0.0, 90.0)
    delta = res.delta + (rng.normal(0, noise_delta, res.delta.shape) if noise_delta else 0)
    delta = (delta + 180.0) % 360.0 - 180.0
    sp = sigma_psi if sigma_psi is not None else (noise_psi or 0.01)
    sd = sigma_delta if sigma_delta is not None else (noise_delta or 0.05)
    dp = sdp = None
    if include_depol:
        base = res.depol if res.depol is not None else np.zeros_like(res.psi)
        dp = 100.0 * base + (rng.normal(0, noise_depol, base.shape) if noise_depol else 0)
        if noise_depol:
            dp = np.clip(dp, 0.0, 100.0)
        sdp = np.full(base.shape, noise_depol or 0.1)
    data = EllipsometryData(wavelength=wl, angles=angles, psi=psi, delta=delta,
                            sigma_psi=np.full(psi.shape, sp), sigma_delta=np.full(psi.shape, sd),
                            source='generated', depol=dp, sigma_depol=sdp)
    T = None
    if include_T:
        if res.T is None:
            raise ValueError('這個模型算不出 T（基板需為有限厚度）')
        Tv = res.T + (rng.normal(0, noise_T, res.T.shape) if noise_T else 0)
        if noise_T:
            Tv = np.clip(Tv, 0.0, 1.0)
        sT = sigma_T if sigma_T is not None else (noise_T or 0.001)
        T = TransmissionData(wavelength=wl, T=Tv,
                             sigma_T=np.full(Tv.shape, sT), source='generated',
                             angle=float(T_angle), polarization=T_pol)
    return data, T
