"""
單位換算工具

慣例：
    - 內部計算永遠用 eV（振盪器模型標準單位）
    - 對外 API 可接受 nm，自動轉換

常數：
    hc = 1239.841984 eV·nm  (h·c, 用於 λ ↔ E 換算)
"""
import numpy as np

# 物理常數（NIST 2019 CODATA）
HC_eVnm = 1239.841984      # h·c in eV·nm


def nm_to_eV(wavelength_nm):
    """波長 (nm) → 光子能量 (eV)"""
    return HC_eVnm / np.asarray(wavelength_nm)


def eV_to_nm(energy_eV):
    """光子能量 (eV) → 波長 (nm)"""
    return HC_eVnm / np.asarray(energy_eV)
