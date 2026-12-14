"""
Ellipsometry Fit Tool — Streamlit GUI（舊版，桌面版請改用 webapp/desktop.py）

啟動方式（舊版）：
    streamlit run gui/app.py

建議改用桌面版：
    python webapp/desktop.py（或 run_web.sh / run_web.bat）

特色：
    - 拖曳上傳 .dat 檔
    - 下拉選單選基板、薄膜材料
    - 互動式設參數初始值與上下界
    - 即時擬合 + plotly 互動圖
    - 一鍵下載 config 與結果
"""
import os
import sys
import io
import json
import time
import threading
import tempfile
import base64
from pathlib import Path

# 把專案根目錄加到 path（讓 ellipsometry 模組可被 import）
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import yaml
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ellipsometry.core.io import read_reflection, read_transmission
from ellipsometry.core.dispersion import MaterialLibrary, OSC_PARAMS, osc_param_labels
from ellipsometry.core.units import HC_eVnm

# 有 WVASE style 選項的振盪器與選項說明
STYLE_TYPES = {'lorentz', 'gaussian', 'harmonic', 'tolo', 'cppb'}
STYLE_LABELS = {0: '.0 — Amp = 峰高 (eV)', 1: '.1 — Amp/Br = 峰高 (eV)',
                2: '.2 — Amp·En/Br = 峰高 (eV)', 5: '.5 — 同 .0，En/Br 用 cm⁻¹',
                6: '.6 — 同 .1，cm⁻¹', 7: '.7 — 同 .2，cm⁻¹'}
NON_FIT_OSC_PARAMS = {'mu'}       # CPPB 指數為離散值，不擬合
from ellipsometry.core.fitter import Fitter


# =============================================================================
# 頁面設定
# =============================================================================
st.set_page_config(
    page_title='Ellipsometry Fit Tool',
    page_icon='🔬',
    layout='wide',
)

# Sticky 開始 fit 按鈕（CSS 讓 sidebar 內帶 .sticky-fit class 的元素貼底）
st.markdown('''
<style>
section[data-testid="stSidebar"] div[data-testid="stVerticalBlock"]
    div.element-container:has(.sticky-fit-marker) {
    position: sticky;
    bottom: 0;
    background: var(--background-color);
    padding-top: 8px;
    padding-bottom: 8px;
    z-index: 999;
    border-top: 1px solid rgba(128,128,128,0.3);
}
</style>
''', unsafe_allow_html=True)

st.title('🔬 Ellipsometry Fit Tool（舊版 Streamlit GUI）')
st.caption('擬合 ψ, Δ, T 量測資料到光學模型 — 舊版介面，桌面版請改用 `webapp/desktop.py`（`run_web.sh` / `run_web.bat`）')


# =============================================================================
# 暫存區（session state）初始化
# =============================================================================
def default_film(name='thin_film', material='Au'):
    """產生一個預設薄膜 dict"""
    return {
        'name': name,
        'material_source': 'built-in',
        'material_builtin': material,
        'thickness_nm': 50.0,
        'fit_thickness': True,
        'thickness_bounds': [10.0, 200.0],
        'coherent': True,
        'gen_osc': {
            'e1_offset': 1.0,
            'egap': 0.0,
            'uv_pole': {'position': 20.0, 'A': 40000.0, 'use': False},   # WVASE A (eV²)
            'ir_pole': {'position': 0.001, 'A': 0.0, 'use': False},
            'oscillators': [
                {'type': 'lorentz', 'amp': 2.5, 'en': 2.7, 'br': 0.3,
                 'active': True, 'fit': True,
                 'bounds': {'amp': [0.0, 10.0], 'en': [0.5, 6.5], 'br': [0.05, 2.0]}},
                {'type': 'lorentz', 'amp': 1.8, 'en': 4.5, 'br': 0.5,
                 'active': True, 'fit': True,
                 'bounds': {'amp': [0.0, 10.0], 'en': [0.5, 6.5], 'br': [0.05, 2.0]}},
            ],
        },
    }


if 'films' not in st.session_state:
    st.session_state.films = [default_film()]

for key, default in [
    ('fit_result', None), ('data', None), ('T_data', None),
    ('fit_thread', None), ('fit_abort_event', None),
    ('fit_result_box', None),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# 判斷目前是否擬合中
fit_running = (st.session_state.fit_thread is not None
               and st.session_state.fit_thread.is_alive())


# =============================================================================
# 內建材料清單
# =============================================================================
AVAILABLE_MATERIALS = MaterialLibrary.list_available()


# =============================================================================
# Sidebar：設定區
# =============================================================================
# =============================================================================
# 預設 Preset 定義
# =============================================================================
PRESETS = {
    'best': {
        'label': '🌟 Best（我們推薦）',
        'description': '最現代的設定：sin/cos Δ 殘差、PCHIP 插值、可選 robust loss',
        'max_iter': 35,
        'delta_residual_mode': 'sin_cos',
        'loss': 'linear',
        'method': 'leastsq',
        'two_stage': False,
        'sigma_psi': 0.5,
        'sigma_delta': 1.0,
        'sigma_T': 0.01,
        'material_interpolation': 'pchip',
    },
    'wvase': {
        'label': '📐 WVASE 相容（接近 WVASE32 預設）',
        'description': '對應 WVASE32 行為：wrap Δ、linear loss、線性插值、LM',
        'max_iter': 35,
        'delta_residual_mode': 'wrap',
        'loss': 'linear',
        'method': 'leastsq',
        'two_stage': False,
        'sigma_psi': 0.5,
        'sigma_delta': 1.0,
        'sigma_T': 0.01,
        'material_interpolation': 'linear',
    },
    'global_search': {
        'label': '🔍 全域搜索（初始值不確定時）',
        'description': '兩段式 DE → LM。慢但穩，適合「只知道大概值」',
        'max_iter': 35,
        'delta_residual_mode': 'sin_cos',
        'loss': 'soft_l1',
        'method': 'leastsq',
        'two_stage': True,
        'sigma_psi': 0.5,
        'sigma_delta': 1.0,
        'sigma_T': 0.01,
        'material_interpolation': 'pchip',
    },
    'robust': {
        'label': '🛡️ Robust（雜訊/outlier 多時）',
        'description': 'huber loss 抵抗壞點，sin/cos Δ',
        'max_iter': 50,
        'delta_residual_mode': 'sin_cos',
        'loss': 'huber',
        'method': 'least_squares',
        'two_stage': False,
        'sigma_psi': 0.5,
        'sigma_delta': 1.0,
        'sigma_T': 0.01,
        'material_interpolation': 'pchip',
    },
}

# 初始化 preset 選擇
if 'preset_name' not in st.session_state:
    st.session_state.preset_name = 'best'
if 'preset_overrides' not in st.session_state:
    # 使用者手動覆寫過的欄位（preset 切換時不蓋掉）
    st.session_state.preset_overrides = set()


def current_preset() -> dict:
    """目前選用的 preset（套用 overrides 後）"""
    base = dict(PRESETS[st.session_state.preset_name])
    # overrides 已存在 session_state（GUI 元件自動同步），這裡只負責預設值
    return base


with st.sidebar:
    st.header('⚙️ 設定')

    # ----- 0. Preset 切換 -----
    with st.expander('🎛️ 0. 預設組合 (Preset)', expanded=True):
        new_preset = st.radio(
            '選一個 preset 一鍵套用設定：',
            options=list(PRESETS.keys()),
            format_func=lambda k: PRESETS[k]['label'],
            index=list(PRESETS.keys()).index(st.session_state.preset_name),
            help='下方欄位仍可手動覆寫。切 preset 不會蓋掉你手動改過的值。',
        )
        if new_preset != st.session_state.preset_name:
            st.session_state.preset_name = new_preset
            # 切 preset 時清除手動覆寫
            st.session_state.preset_overrides = set()
            st.rerun()
        st.caption(PRESETS[st.session_state.preset_name]['description'])

    preset = current_preset()

    # ----- 1. 上傳資料 -----
    with st.expander('📂 1. 上傳資料', expanded=True):
        st.markdown('支援 WVASE 長/寬格式')

        # 提供範例資料按鈕
        col_a, col_b = st.columns([1, 1])
        with col_a:
            use_demo = st.button('🎯 用範例', use_container_width=True, disabled=fit_running)
        with col_b:
            clear_demo = st.button('🗑 清除', use_container_width=True, disabled=fit_running)

        if use_demo:
            st.session_state.data = read_reflection(
                str(ROOT / 'data' / 'sample1_Au50_sapphire' / 'R_long.dat'))
            st.session_state.T_data = read_transmission(
                str(ROOT / 'data' / 'sample1_Au50_sapphire' / 'T.dat'))
            st.success('已載入：50 nm Au / sapphire 範例')

        if clear_demo:
            st.session_state.data = None
            st.session_state.T_data = None
            st.session_state.fit_result = None

        # 上傳檔案（記錄檔名／大小／file_id 簽章，避免每次 rerun 重複解析或蓋掉範例／清除）
        R_file = st.file_uploader('反射 R.dat（含 ψ, Δ 多角度）', type=['dat', 'txt', 'csv'], disabled=fit_running)
        T_file = st.file_uploader('穿透 T.dat（normal incidence，可選）', type=['dat', 'txt', 'csv'], disabled=fit_running)

        if R_file is None:
            st.session_state.pop('_last_R_sig', None)
        elif not use_demo and not clear_demo:
            r_sig = (R_file.name, R_file.size, getattr(R_file, 'file_id', None))
            if st.session_state.get('_last_R_sig') != r_sig:
                with tempfile.NamedTemporaryFile(suffix='.dat', delete=False, mode='wb') as f:
                    f.write(R_file.getvalue())
                    tmp_path = f.name
                try:
                    st.session_state.data = read_reflection(tmp_path)
                    st.session_state._last_R_sig = r_sig
                    st.success(f'✓ 讀取 {R_file.name}')
                except Exception as e:
                    st.error(f'讀取失敗：{e}')
                finally:
                    if os.path.exists(tmp_path):
                        os.unlink(tmp_path)

        if T_file is None:
            st.session_state.pop('_last_T_sig', None)
        elif not use_demo and not clear_demo:
            t_sig = (T_file.name, T_file.size, getattr(T_file, 'file_id', None))
            if st.session_state.get('_last_T_sig') != t_sig:
                with tempfile.NamedTemporaryFile(suffix='.dat', delete=False, mode='wb') as f:
                    f.write(T_file.getvalue())
                    tmp_path = f.name
                try:
                    st.session_state.T_data = read_transmission(tmp_path)
                    st.session_state._last_T_sig = t_sig
                    st.success(f'✓ 讀取 {T_file.name}')
                except Exception as e:
                    st.error(f'讀取失敗：{e}')
                finally:
                    if os.path.exists(tmp_path):
                        os.unlink(tmp_path)

        # 顯示資料摘要
        if st.session_state.data is not None:
            d = st.session_state.data
            st.info(f'**反射:** {len(d.wavelength)} 點，AOI={d.angles}，'
                    f'{d.wavelength.min():.0f}-{d.wavelength.max():.0f} nm')
        if st.session_state.T_data is not None:
            t = st.session_state.T_data
            st.info(f'**穿透:** {len(t.wavelength)} 點，'
                    f'{t.wavelength.min():.0f}-{t.wavelength.max():.0f} nm')

    # ----- 2. 波長範圍 -----
    with st.expander('📏 2. 波長範圍 (nm)'):
        if st.session_state.data is not None:
            d = st.session_state.data
            wmin, wmax = float(d.wavelength.min()), float(d.wavelength.max())
        else:
            wmin, wmax = 300.0, 2000.0
        wl_range = st.slider(
            '擬合範圍', min_value=wmin, max_value=wmax,
            value=(wmin, wmax), step=10.0,
        )

    # ----- 3. 基板 -----
    with st.expander('🪨 3. 基板', expanded=True):
        substrate_choice = st.selectbox(
            '基板類型',
            options=['Si', 'MgO', 'Al2O3 (sapphire)', 'SiO2 (bulk)', 'SiO2 / Si (thermal oxide)'],
            help='選擇實驗用基板。SiO2/Si 是兩層結構。',
        )

        if substrate_choice == 'SiO2 / Si (thermal oxide)':
            sio2_d = st.number_input('熱氧化 SiO2 厚度 (nm)', value=285.0, min_value=1.0, max_value=10000.0)
            fit_sio2 = st.checkbox('擬合 SiO2 厚度', value=False)

        substrate_d_mm = st.number_input(
            '基板厚度 (mm)', value=1.0,
            min_value=0.001, max_value=100.0, step=0.1,
            format='%.3f',
            help='典型 Si wafer ≈ 0.5 mm，玻璃 1 mm。透明基板會走非相干疊加。',
        )
        substrate_d = substrate_d_mm * 1_000_000.0   # 轉成 nm 給內部使用

    # ----- 4. 薄膜（多層支援）-----
    with st.expander(f'🎬 4. 薄膜（共 {len(st.session_state.films)} 層）', expanded=True):
        # 加減層按鈕
        c_add, c_del = st.columns(2)
        with c_add:
            if st.button('➕ 加一層膜', use_container_width=True):
                st.session_state.films.append(
                    default_film(name=f'film_{len(st.session_state.films)+1}', material='SiO2')
                )
                st.rerun()
        with c_del:
            if st.button('➖ 刪最後層', use_container_width=True,
                         disabled=len(st.session_state.films) <= 1):
                st.session_state.films.pop()
                st.rerun()

        # 每層獨立設定（用 tab 區分多層）
        if len(st.session_state.films) > 1:
            tabs = st.tabs([f'#{i+1} {f["name"]}' for i, f in enumerate(st.session_state.films)])
        else:
            tabs = [st.container()]

        for fi, (tab, film) in enumerate(zip(tabs, st.session_state.films)):
            with tab:
                kp = f'film{fi}_'    # key prefix
                film['name'] = st.text_input('膜層名稱', value=film['name'], key=kp+'name')

                film['material_source'] = st.radio(
                    '材料來源',
                    options=['built-in', 'GenOsc (擬合模型)'],
                    index=0 if film['material_source'] == 'built-in' else 1,
                    horizontal=True, key=kp+'msrc',
                )

                if film['material_source'] == 'built-in':
                    film['material_builtin'] = st.selectbox(
                        '材料', options=AVAILABLE_MATERIALS,
                        index=AVAILABLE_MATERIALS.index(film['material_builtin'])
                              if film['material_builtin'] in AVAILABLE_MATERIALS else 0,
                        key=kp+'mbi',
                    )

                cc1, cc2 = st.columns([2, 1])
                with cc1:
                    film['thickness_nm'] = st.number_input(
                        '厚度初始值 (nm)', value=film['thickness_nm'],
                        min_value=0.1, max_value=10000.0, key=kp+'d',
                    )
                with cc2:
                    film['fit_thickness'] = st.checkbox(
                        '擬合厚度', value=film['fit_thickness'], key=kp+'fitd')
                if film['fit_thickness']:
                    c1, c2 = st.columns(2)
                    with c1:
                        film['thickness_bounds'][0] = st.number_input(
                            '下限', value=film['thickness_bounds'][0], key=kp+'dlo')
                    with c2:
                        film['thickness_bounds'][1] = st.number_input(
                            '上限', value=film['thickness_bounds'][1], key=kp+'dhi')

                # ----- GenOsc 振盪器（只在選 GenOsc 時顯示）-----
                if film['material_source'] == 'GenOsc (擬合模型)':
                    st.markdown('##### 🌀 GenOsc 振盪器')
                    go_cfg = film['gen_osc']

                    cc1, cc2, cc3, cc4 = st.columns([2, 1, 1, 2])
                    with cc1:
                        go_cfg['e1_offset'] = st.number_input(
                            'ε∞ (e1 offset)', value=go_cfg['e1_offset'], key=kp+'e1o')
                    # e1_offset bounds（DE 必需）
                    go_cfg.setdefault('e1_offset_bounds', [0.5, 10.0])
                    with cc2:
                        go_cfg['e1_offset_bounds'][0] = st.number_input(
                            'ε∞ 下限', value=float(go_cfg['e1_offset_bounds'][0]),
                            key=kp+'e1olo')
                    with cc3:
                        go_cfg['e1_offset_bounds'][1] = st.number_input(
                            'ε∞ 上限', value=float(go_cfg['e1_offset_bounds'][1]),
                            key=kp+'e1ohi')
                    with cc4:
                        go_cfg['egap'] = st.number_input(
                            'Egap (eV)', value=go_cfg['egap'], key=kp+'egap')

                    with st.expander('UV/IR Poles'):
                        c1, c2 = st.columns(2)
                        with c1:
                            go_cfg['uv_pole']['use'] = st.checkbox(
                                '啟用 UV pole', value=go_cfg['uv_pole']['use'], key=kp+'uvu')
                            if go_cfg['uv_pole']['use']:
                                go_cfg['uv_pole']['position'] = st.number_input(
                                    'UV pos (eV)', value=go_cfg['uv_pole']['position'],
                                    min_value=5.0, max_value=50.0, key=kp+'uvp')
                                go_cfg['uv_pole']['A'] = st.number_input(
                                    'UV A (eV²)', value=float(go_cfg['uv_pole'].get('A', 0.0)), key=kp+'uvm')
                        with c2:
                            go_cfg['ir_pole']['use'] = st.checkbox(
                                '啟用 IR pole', value=go_cfg['ir_pole']['use'], key=kp+'iru')
                            if go_cfg['ir_pole']['use']:
                                go_cfg['ir_pole']['position'] = st.number_input(
                                    'IR pos (eV)', value=go_cfg['ir_pole']['position'], key=kp+'irp')
                                go_cfg['ir_pole']['A'] = st.number_input(
                                    'IR A (eV²)', value=float(go_cfg['ir_pole'].get('A', 0.0)), key=kp+'irm')

                    # 振盪器數量
                    cc1, cc2, cc3 = st.columns([1, 1, 2])
                    with cc1:
                        if st.button('➕ 加 Osc', key=kp+'addosc'):
                            go_cfg['oscillators'].append({
                                'type': 'lorentz', 'amp': 1.0, 'en': 3.0, 'br': 0.3,
                                'active': True, 'fit': True,
                                'bounds': {'amp': [0.0, 10.0], 'en': [0.5, 6.5], 'br': [0.05, 2.0]},
                            })
                            st.rerun()
                    with cc2:
                        if st.button('➖ 刪 Osc', key=kp+'delosc',
                                     disabled=len(go_cfg['oscillators']) <= 1):
                            go_cfg['oscillators'].pop()
                            st.rerun()
                    with cc3:
                        st.caption(f'共 {len(go_cfg["oscillators"])} 個振盪器')

                    for i, osc in enumerate(go_cfg['oscillators']):
                        osc.setdefault('bounds', {'amp': [0.0, 10.0],
                                                  'en': [0.5, 6.5],
                                                  'br': [0.05, 2.0]})
                        with st.container(border=True):
                            OSC_TYPE_OPTS = ['lorentz', 'gaussian', 'drude', 'drude_rt',
                                             'tauc_lorentz', 'harmonic', 'cody_lorentz',
                                             'tolo', 'cppb', 'cpm0', 'cpm1', 'cpm2',
                                             'cpm3', 'tanguy']
                            cc1, cc2, cc3 = st.columns([2, 1, 1])
                            with cc1:
                                # 若舊 osc type 不在新清單，預設第一個
                                cur_idx = (OSC_TYPE_OPTS.index(osc['type'])
                                            if osc['type'] in OSC_TYPE_OPTS else 0)
                                osc['type'] = st.selectbox(
                                    f'Osc #{i+1} 類型', options=OSC_TYPE_OPTS,
                                    index=cur_idx, key=f'{kp}otype_{i}',
                                )
                            with cc2:
                                osc['active'] = st.checkbox('啟用', value=osc['active'],
                                                            key=f'{kp}oact_{i}')
                            with cc3:
                                osc['fit'] = st.checkbox('🔧 擬合', value=osc['fit'],
                                                         key=f'{kp}ofit_{i}')
                            # WVASE 振幅 style（Vol2 8-9）：0/1/2 = eV，5/6/7 = cm⁻¹
                            if osc['type'] in STYLE_TYPES:
                                st_opts = ['預設'] + list(STYLE_LABELS)
                                cur = osc.get('style')
                                st_idx = (list(STYLE_LABELS).index(cur) + 1
                                          if cur in STYLE_LABELS else 0)
                                st_sel = st.selectbox(
                                    'Style（振幅定義與單位）', options=st_opts, index=st_idx,
                                    format_func=lambda v: ('預設（舊版行為）' if v == '預設'
                                                           else STYLE_LABELS[v]),
                                    key=f'{kp}ostyle_{i}')
                                osc['style'] = None if st_sel == '預設' else st_sel
                            # 依振盪器類型顯示對應的參數欄
                            needed = OSC_PARAMS[osc['type']]
                            labels = osc_param_labels(osc['type'])
                            # 確保 bounds dict 有需要的 key
                            default_bounds = {
                                'amp': [0.0, 100.0] if osc['type'] == 'drude' else [0.0, 10.0],
                                'en':  [0.5, 6.5],
                                'br':  [0.01, 5.0] if osc['type'] == 'drude' else [0.05, 2.0],
                                'Eg':  [0.0, 5.0],
                                'Ep':  [0.0, 5.0], 'Et': [0.0, 1.0], 'Eu': [0.01, 5.0],
                                'elo': [0.0, 1.0], 'blo': [0.0, 0.1],
                                'mu':  [-0.5, 0.5], 'phase': [-3.1416, 3.1416],
                                'R':   [0.0, 0.5], 'lng': [-5.0, 10.0],
                            }
                            # 各參數的合理步進（不同類型不同）
                            param_steps = {
                                'amp': 0.1, 'en': 0.05, 'br': 0.01, 'Eg': 0.05,
                                'rho': 1e-6, 'tau': 1.0,
                            }
                            # 表頭
                            hc1, hc2, hc3 = st.columns(3)
                            hc1.caption('Value')
                            hc2.caption('min')
                            hc3.caption('max')

                            # drude_rt 預設 bounds
                            default_bounds.update({
                                'rho': [1e-8, 1e-3],
                                'tau': [1.0, 200.0],
                            })

                            for pname in needed:
                                osc.setdefault(pname, 0.0)
                                if pname not in osc.get('bounds', {}):
                                    osc.setdefault('bounds', {})
                                    osc['bounds'][pname] = list(default_bounds[pname])

                                disp_name, unit, meaning = labels.get(pname,
                                    (pname.title(), '', ''))
                                label_str = f'{disp_name} ({unit})' if unit else disp_name
                                step_val = param_steps.get(pname, 0.1)
                                # 1) 參數名稱 + 說明（整列 caption）
                                st.caption(f'**{label_str}** — {meaning}')
                                # 2) 三等寬欄：value | min | max（皆 collapsed label）
                                pc1, pc2, pc3 = st.columns(3)
                                with pc1:
                                    osc[pname] = st.number_input(
                                        f'{pname}_val', value=float(osc[pname]),
                                        step=step_val, format='%.4g',
                                        key=f'{kp}o{pname}_{i}',
                                        label_visibility='collapsed',
                                    )
                                with pc2:
                                    osc['bounds'][pname][0] = st.number_input(
                                        f'{pname}_lo', value=float(osc['bounds'][pname][0]),
                                        step=step_val, format='%.4g',
                                        key=f'{kp}o{pname}lo_{i}',
                                        label_visibility='collapsed')
                                with pc3:
                                    osc['bounds'][pname][1] = st.number_input(
                                        f'{pname}_hi', value=float(osc['bounds'][pname][1]),
                                        step=step_val, format='%.4g',
                                        key=f'{kp}o{pname}hi_{i}',
                                        label_visibility='collapsed')

    # ----- 6. 擬合設定 -----
    with st.expander('⚙️ 6. 擬合設定（preset 已套用，可手動覆寫）', expanded=False):
        fit_target = st.radio(
            '擬合目標',
            options=['both', 'e2_only', 'e1_only'],
            help='both: 直接擬合 Ψ/Δ/T (WVASE 預設)\n'
                 'e2_only: 先反推 ε，再擬合 ε2 (WVASE 進階用)\n'
                 'e1_only: 同上但 fit ε1',
        )

        # 用 preset 預設值，使用者可改
        method_options = ['leastsq', 'least_squares', 'differential_evolution']
        fit_method = st.selectbox(
            '演算法', options=method_options,
            index=method_options.index(preset['method']),
            help='leastsq: MINPACK LM (WVASE 一致，最快)\n'
                 'least_squares: 支援 robust loss\n'
                 'differential_evolution: 全域搜索（慢）',
            key=f'_method_{st.session_state.preset_name}',
        )

        max_iter = st.number_input(
            'Max iterations',
            value=preset['max_iter'], min_value=5, max_value=1000,
            help='與 WVASE 對齊：LM 迭代次數，預設 35。\n'
                 '內部自動換算為 max_nfev = max_iter × (參數數+1)',
            key=f'_max_iter_{st.session_state.preset_name}',
        )

        st.markdown('**Δ 殘差模式**')
        delta_opts = ['sin_cos', 'wrap', 'raw']
        delta_mode = st.radio(
            '',
            options=delta_opts,
            index=delta_opts.index(preset['delta_residual_mode']),
            help='sin_cos (推薦): 把 Δ 拆 sin/cos 兩殘差，避免 ±180° 跳變\n'
                 'wrap: 標準寫法，殘差自動 mod 360（WVASE 行為）\n'
                 'raw: 不處理（debug 用）',
            horizontal=True,
            label_visibility='collapsed',
            key=f'_delta_{st.session_state.preset_name}',
        )

        st.markdown('**Robust loss (對抗 outlier)**')
        loss_opts = ['linear', 'soft_l1', 'huber', 'cauchy', 'arctan']
        loss_fn = st.selectbox(
            '',
            options=loss_opts,
            index=loss_opts.index(preset['loss']),
            help='linear: 標準 χ²（壞點主導 fit）\n'
                 'soft_l1: 平滑 L1，小殘差 ~ r²，大殘差 ~ |r|\n'
                 'huber: 顯式 outlier 門檻\n'
                 'cauchy: 對 outlier 最不敏感（壞點完全忽略）\n'
                 '\n選了非 linear 會自動切到 least_squares method',
            label_visibility='collapsed',
            key=f'_loss_{st.session_state.preset_name}',
        )

        two_stage = st.checkbox(
            '🔍 兩段式：DE 全域搜索 → LM 精調',
            value=preset['two_stage'],
            help='不確定初始值時開啟（會比較慢，每個 residual call ~2 秒，'
                 'DE 約 300 次 = 10 分鐘）。\n'
                 '對「只知道大概厚度」或「多振盪器 GenOsc」特別有用。',
            key=f'_2stage_{st.session_state.preset_name}',
        )

        st.markdown('**測量誤差 σ（WVASE-style weighting）**')
        c1, c2, c3 = st.columns(3)
        with c1:
            sigma_psi = st.number_input('σ_Ψ (deg)', value=preset['sigma_psi'],
                                        min_value=0.001,
                                        key=f'_spsi_{st.session_state.preset_name}')
        with c2:
            sigma_delta = st.number_input('σ_Δ (deg)', value=preset['sigma_delta'],
                                          min_value=0.001,
                                          key=f'_sdel_{st.session_state.preset_name}')
        with c3:
            sigma_T = st.number_input('σ_T', value=preset['sigma_T'],
                                      min_value=0.0001,
                                      key=f'_sT_{st.session_state.preset_name}')

    # ---- Sticky 開始/中斷按鈕（CSS 把這個 container 釘在左下）----
    st.markdown('<div class="sticky-fit-marker"></div>', unsafe_allow_html=True)
    c_run, c_abort = st.columns([3, 1])
    with c_run:
        run_fit = st.button('🚀 開始擬合', type='primary', use_container_width=True,
                            disabled=(st.session_state.data is None or fit_running))
    with c_abort:
        if st.button('⛔ 中斷', use_container_width=True, disabled=not fit_running):
            if st.session_state.fit_abort_event:
                st.session_state.fit_abort_event.set()
    if st.session_state.data is None:
        st.caption('👆 請先上傳資料或點「用範例」')
    if fit_running:
        st.caption('⏳ 擬合中... 按「中斷」可停止')

    # ----- 7. Save / Load Session -----
    with st.expander('💾 儲存 / 載入 Session（YAML）'):
        st.caption('把目前所有設定（layers + fit options + preset）打包成 YAML，'
                   '下次上傳即可還原。資料檔需另外上傳。')
        # Save
        if st.session_state.fit_result or st.session_state.films:
            session_dump = {
                'preset_name': st.session_state.preset_name,
                'films': st.session_state.films,
                'substrate_choice': substrate_choice,
                'substrate_thickness_nm': substrate_d,
                'sio2_thermal_thickness': sio2_d if substrate_choice == 'SiO2 / Si (thermal oxide)' else None,
                'fit_sio2': fit_sio2 if substrate_choice == 'SiO2 / Si (thermal oxide)' else False,
                'wavelength_range': list(wl_range),
                'fit_options': {
                    'target': fit_target, 'method': fit_method, 'max_iter': max_iter,
                    'delta_residual_mode': delta_mode, 'loss': loss_fn,
                    'two_stage': two_stage,
                    'sigma_psi': sigma_psi, 'sigma_delta': sigma_delta, 'sigma_T': sigma_T,
                },
            }
            st.download_button(
                '📥 下載 session (yaml)',
                data=yaml.dump(session_dump, allow_unicode=True, default_flow_style=False),
                file_name='ellipsometry_session.yaml', mime='text/yaml',
                use_container_width=True,
            )
        # Load（記錄簽章避免無限 st.rerun() 迴圈，並清除舊 film* widget keys）
        sess_upload = st.file_uploader('📤 上傳 session', type=['yaml', 'yml'],
                                       key='_sess_upload')
        if sess_upload is None:
            st.session_state.pop('_last_sess_sig', None)
        else:
            s_sig = (sess_upload.name, sess_upload.size, getattr(sess_upload, 'file_id', None))
            if st.session_state.get('_last_sess_sig') != s_sig:
                try:
                    loaded = yaml.safe_load(sess_upload.getvalue())
                    if not isinstance(loaded, dict):
                        raise ValueError('YAML 內容必須是字典格式')
                    for k in [k for k in st.session_state.keys() if k.startswith('film')]:
                        del st.session_state[k]
                    st.session_state.preset_name = loaded.get('preset_name', 'best')
                    st.session_state.films = loaded.get('films', [default_film()])
                    st.session_state._last_sess_sig = s_sig
                    st.success('✓ Session 載入成功，重新整理頁面')
                    st.rerun()
                except Exception as e:
                    st.error(f'載入失敗：{e}')


# =============================================================================
# 主畫面：結果區
# =============================================================================

# ----- 函式：把 sidebar 設定轉成 config dict -----
def build_config():
    layers = [{'name': 'ambient', 'material': 'air', 'thickness': 'infinite'}]

    # 薄膜（多層）
    for film in st.session_state.films:
        if film['material_source'] == 'built-in':
            mat = film['material_builtin']
        else:
            go_cfg = film['gen_osc']
            # 依振盪器類型只收集需要的參數做 fit
            fit_paths = ['e1_offset']
            bounds = {'e1_offset': list(go_cfg.get('e1_offset_bounds', [0.5, 10.0]))}
            for i, osc in enumerate(go_cfg['oscillators']):
                needed_params = OSC_PARAMS[osc['type']]
                if osc.get('active', True) and osc.get('fit', True):
                    for pname in needed_params:
                        if pname in NON_FIT_OSC_PARAMS:
                            continue
                        fit_paths.append(f'oscillators[{i}].{pname}')
                        if pname in osc.get('bounds', {}):
                            bounds[f'oscillators[{i}].{pname}'] = list(osc['bounds'][pname])

            mat = {
                'model': 'gen_osc',
                'layer': {
                    'e1_offset': go_cfg['e1_offset'],
                    'egap': go_cfg['egap'],
                    'poles': {},
                },
                # 振盪器只塞需要的欄位（避免 Drude 的 en 被當作有意義的初始值）
                'oscillators': [
                    {**{'type': o['type'], 'active': o.get('active', True)},
                     **({'style': o['style']} if o.get('style') is not None else {}),
                     **{p: o.get(p, 0.0) for p in OSC_PARAMS[o['type']]}}
                    for o in go_cfg['oscillators']
                ],
                'params': {
                    'e1_offset': go_cfg['e1_offset'],
                    'oscillators': [
                        {p: o.get(p, 0.0) for p in OSC_PARAMS[o['type']]}
                        for o in go_cfg['oscillators']
                    ],
                },
                'fit': fit_paths,
                'bounds': bounds,
            }
            if go_cfg['uv_pole']['use']:
                mat['layer']['poles']['uv'] = {
                    'position': go_cfg['uv_pole']['position'],
                    'A': go_cfg['uv_pole'].get('A', 0.0),
                }
            if go_cfg['ir_pole']['use']:
                mat['layer']['poles']['ir'] = {
                    'position': go_cfg['ir_pole']['position'],
                    'A': go_cfg['ir_pole'].get('A', 0.0),
                }

        layer_dict = {
            'name': film['name'],
            'material': mat,
            'thickness': film['thickness_nm'],
            'coherent': film['coherent'],
            'fit_thickness': film['fit_thickness'],
            'thickness_bounds': film['thickness_bounds'],
        }
        layers.append(layer_dict)

    # 基板
    if substrate_choice == 'SiO2 / Si (thermal oxide)':
        layers.append({
            'name': 'SiO2_thermal', 'material': 'SiO2',
            'thickness': sio2_d, 'coherent': True,
            'fit_thickness': fit_sio2,
            'thickness_bounds': [50, 1000],
        })
        layers.append({
            'name': 'Si_substrate', 'material': 'Si',
            'thickness': substrate_d, 'coherent': False, 'fit_thickness': False,
        })
    else:
        sub_mat = {
            'Si': 'Si', 'MgO': 'MgO', 'Al2O3 (sapphire)': 'Al2O3',
            'SiO2 (bulk)': 'SiO2',
        }[substrate_choice]
        layers.append({
            'name': 'substrate', 'material': sub_mat,
            'thickness': substrate_d, 'coherent': False, 'fit_thickness': False,
        })

    return {
        'layers': layers,
        'fit': {
            'target': fit_target,
            'method': fit_method,
            'max_iter': max_iter,
            'delta_residual_mode': delta_mode,
            'loss': loss_fn,
            'two_stage': two_stage,
            'weighting': {
                'sigma_psi': sigma_psi,
                'sigma_delta': sigma_delta,
                'sigma_T': sigma_T,
            },
        },
    }


# ----- 跑擬合（threading + 輪詢，讓 abort 真的能用）-----
if run_fit and not fit_running:
    config = build_config()
    data = st.session_state.data.crop_wavelength(*wl_range)
    T_data = st.session_state.T_data
    if T_data is not None:
        T_data = T_data.crop_wavelength(*wl_range)

    # 建立 abort event 與 result holder
    abort_event = threading.Event()
    result_box = {}

    def _fit_worker():
        try:
            fitter = Fitter(config, data, T_data)
            r = fitter.fit(verbose=False, abort_check=abort_event.is_set)
            # FitResult 內含 _lmfit_result 不易 pickle，留著但小心使用
            result_box['result'] = r
            result_box['aborted'] = abort_event.is_set()
        except Exception as e:
            import traceback
            result_box['error'] = str(e)
            result_box['traceback'] = traceback.format_exc()

    t = threading.Thread(target=_fit_worker, daemon=True)
    t.start()
    st.session_state.fit_thread = t
    st.session_state.fit_abort_event = abort_event
    st.session_state.fit_result_box = result_box
    st.session_state.last_config = config
    st.rerun()

# ----- 輪詢執行緒（fit 仍在跑時，0.5 秒重整一次讓 abort 按鈕能被處理）-----
if fit_running:
    time.sleep(0.5)
    st.rerun()

# ----- fit 完成（thread 不在跑了但有結果或錯誤）-----
if (st.session_state.fit_thread is not None
        and not st.session_state.fit_thread.is_alive()):
    box = st.session_state.fit_result_box or {}
    if 'result' in box:
        st.session_state.fit_result = box['result']
        if box.get('aborted'):
            st.warning(f'⚠️ 使用者中斷。最後 MSE = {box["result"].mse:.4e}')
        else:
            st.success(f'✓ 擬合完成，MSE = {box["result"].mse:.4e}，'
                       f'{box["result"].n_iter} evals')
    elif 'error' in box:
        st.error(f'擬合失敗：{box["error"]}')
        with st.expander('Traceback'):
            st.code(box.get('traceback', ''))
    # 清理
    st.session_state.fit_thread = None
    st.session_state.fit_abort_event = None
    st.session_state.fit_result_box = None


# =============================================================================
# 即時預覽區：永遠顯示（GenOsc 模式時最有用）— 對應 WVASE「拖振盪器看 ε」
# =============================================================================

def _render_live_preview():
    """根據 sidebar 當前參數即時計算 model ε，疊在 pseudo-ε 上對比"""
    if st.session_state.data is None:
        return

    # 判斷有沒有 GenOsc film（其他類型 nk 是固定的，預覽用處不大）
    has_genosc = any(f['material_source'] == 'GenOsc (擬合模型)'
                     for f in st.session_state.films)
    if not has_genosc:
        return

    from ellipsometry.core.tmm_calc import pseudo_epsilon
    from ellipsometry.core.units import nm_to_eV
    from ellipsometry.core.dispersion import create_dispersion

    d = st.session_state.data
    # 截取波長範圍與 sidebar 一致
    try:
        d = d.crop_wavelength(*wl_range)
    except Exception:
        pass

    st.subheader('🎚️ 即時模型預覽（調 sidebar 參數同步更新）')
    st.caption('💡 對齊 **量測 ε₂ 峰位置** 是設振盪器初始值的關鍵。'
               '把模型 ε₂ 拖到接近量測 ε₂，再按下方「開始擬合」會收斂得更好。')

    # X 軸單位切換
    col_t, col_u = st.columns([3, 1])
    with col_u:
        prev_unit = st.radio(
            'X', options=['nm', 'eV'], horizontal=True,
            label_visibility='collapsed', key='_prev_unit',
        )

    E_arr = nm_to_eV(d.wavelength)
    if prev_unit == 'nm':
        X_arr, x_label = d.wavelength, 'Wavelength (nm)'
    else:
        X_arr, x_label = E_arr, 'Energy (eV)'

    # === 對每個 GenOsc 薄膜建一個 tab ===
    genosc_films = [(i, f) for i, f in enumerate(st.session_state.films)
                    if f['material_source'] == 'GenOsc (擬合模型)']

    if len(genosc_films) > 1:
        tabs = st.tabs([f'#{i+1} {f["name"]}' for i, f in genosc_films])
    else:
        tabs = [st.container()]

    for (fi, film), tab in zip(genosc_films, tabs):
        with tab:
            # 從 sidebar 設定建 current model
            go_cfg = film['gen_osc']
            mat_spec = {
                'model': 'gen_osc',
                'layer': {
                    'e1_offset': go_cfg['e1_offset'],
                    'egap': go_cfg['egap'],
                    'poles': {},
                },
                'oscillators': [
                    {**{'type': o['type'], 'active': o.get('active', True)},
                     **({'style': o['style']} if o.get('style') is not None else {}),
                     **{p: o.get(p, 0.0) for p in OSC_PARAMS[o['type']]}}
                    for o in go_cfg['oscillators']
                ],
            }
            if go_cfg['uv_pole']['use']:
                mat_spec['layer']['poles']['uv'] = {
                    'position': go_cfg['uv_pole']['position'],
                    'A': go_cfg['uv_pole'].get('A', 0.0),
                }
            if go_cfg['ir_pole']['use']:
                mat_spec['layer']['poles']['ir'] = {
                    'position': go_cfg['ir_pole']['position'],
                    'A': go_cfg['ir_pole'].get('A', 0.0),
                }
            try:
                current_model = create_dispersion(mat_spec)
                model_eps = current_model.epsilon(d.wavelength)
            except Exception as e:
                st.error(f'模型計算失敗: {e}')
                continue

            # ε₁, ε₂ 並列圖
            fig = make_subplots(rows=1, cols=2,
                                subplot_titles=('ε₁', 'ε₂'),
                                shared_xaxes=False)

            # 1) Measured pseudo-ε (3 AOI, semi-transparent markers)
            aoi_colors = ['#888888', '#aaaaaa', '#cccccc']  # 灰階
            for j, ang in enumerate(d.angles):
                eps_p = pseudo_epsilon(d.psi[:, j], d.delta[:, j], ang, 'tmm')
                fig.add_trace(go.Scatter(
                    x=X_arr, y=eps_p.real,
                    name=f'<ε₁> meas {ang}°',
                    mode='markers',
                    marker=dict(size=3, color=aoi_colors[j % 3], opacity=0.5),
                    showlegend=(j == 0),
                ), row=1, col=1)
                fig.add_trace(go.Scatter(
                    x=X_arr, y=eps_p.imag,
                    name=f'<ε₂> meas {ang}°',
                    mode='markers',
                    marker=dict(size=3, color=aoi_colors[j % 3], opacity=0.5),
                    showlegend=False,
                ), row=1, col=2)

            # 2) Current model ε (粗紅線，醒目)
            fig.add_trace(go.Scatter(
                x=X_arr, y=model_eps.real, name='Model ε₁',
                mode='lines', line=dict(color='red', width=2.5),
            ), row=1, col=1)
            fig.add_trace(go.Scatter(
                x=X_arr, y=model_eps.imag, name='Model ε₂',
                mode='lines', line=dict(color='red', width=2.5),
            ), row=1, col=2)

            # 3) 每個 active 振盪器的中心能量豎線
            for i, osc in enumerate(go_cfg['oscillators']):
                if not osc.get('active', True):
                    continue
                if osc['type'] in ('drude', 'drude_rt'):
                    continue   # Drude 沒有 En
                en_val = osc.get('en', 0)
                if en_val <= 0:
                    continue
                x_marker = en_val if prev_unit == 'eV' else HC_eVnm / en_val
                # 範圍內才畫
                if X_arr.min() <= x_marker <= X_arr.max():
                    for col in (1, 2):
                        fig.add_vline(
                            x=x_marker, line_width=1,
                            line_dash='dash', line_color='orange',
                            row=1, col=col,
                        )

            fig.update_xaxes(title_text=x_label)
            fig.update_yaxes(title_text='ε₁', row=1, col=1)
            fig.update_yaxes(title_text='ε₂', row=1, col=2)
            fig.update_layout(height=400, hovermode='x unified',
                              showlegend=True,
                              legend=dict(yanchor='top', y=0.99,
                                          xanchor='left', x=0.01))
            st.plotly_chart(fig, use_container_width=True)

            # 快速指引
            cc1, cc2, cc3 = st.columns(3)
            cc1.metric('振盪器數', sum(1 for o in go_cfg['oscillators']
                                       if o.get('active', True)))
            cc2.metric('Model ε₂ peak',
                       f'{model_eps.imag.max():.2f}')
            # Pseudo ε₂ peak (75°)
            eps_p_75 = pseudo_epsilon(d.psi[:, -1], d.delta[:, -1],
                                       d.angles[-1], 'tmm')
            cc3.metric('Measured <ε₂> peak',
                       f'{eps_p_75.imag.max():.2f}')

            with st.expander('💡 調參數小撇步'):
                st.markdown('''
                - **看 ε₂ 峰位置** → 設 oscillator `En` (橙色虛線顯示中心)
                - **看 ε₂ 峰寬度** → 設 `Br`
                - **看 ε₂ 峰高度** → 設 `Amp`
                - **背景 ε₁** → 用 e1_offset + UV pole
                - 低能量 (IR) ε₁ 很大 → Drude 或 IR pole
                - 量測 `<ε>` 是「視在介電函數」，**形狀對位置對**但**強度不精確**
                  （真實薄膜 ε 強度不同；fit 完看「薄膜 ε」tab 才是真值）
                ''')


_render_live_preview()


# =============================================================================
# 結果顯示
# =============================================================================
result = st.session_state.fit_result

if result is None:
    st.info('👈 在左側設定後按「開始擬合」')

    # 預覽：若有資料，先畫一下 raw data
    if st.session_state.data is not None:
        d = st.session_state.data
        st.subheader('📊 量測資料預覽')
        fig = make_subplots(rows=1, cols=2, subplot_titles=('Ψ (deg)', 'Δ (deg)'))
        for j, ang in enumerate(d.angles):
            fig.add_trace(go.Scatter(x=d.wavelength, y=d.psi[:, j], name=f'AOI={ang}°',
                                     line=dict(width=1.5)), row=1, col=1)
            fig.add_trace(go.Scatter(x=d.wavelength, y=d.delta[:, j], name=f'AOI={ang}°',
                                     showlegend=False, line=dict(width=1.5)), row=1, col=2)
        fig.update_xaxes(title_text='Wavelength (nm)')
        fig.update_layout(height=350, hovermode='x unified')
        st.plotly_chart(fig, use_container_width=True)

        if st.session_state.T_data is not None:
            t = st.session_state.T_data
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=t.wavelength, y=t.T, mode='lines', line=dict(width=1.5)))
            fig2.update_layout(title='Transmission T', xaxis_title='Wavelength (nm)',
                               yaxis_title='T', height=300)
            st.plotly_chart(fig2, use_container_width=True)
else:
    # ---- 結果指標 ----
    col1, col2, col3, col4 = st.columns(4)
    col1.metric(
        '🎯 MSE (WVASE)', f'{result.mse:.4e}',
        help='WVASE-style MSE，可直接與 WVASE 軟體輸出對比。\n'
             '公式：√(1/(2N-M)·Σ[(Ψc-Ψm)/σΨ]²+[(Δc-Δm)/σΔ]²)',
    )
    col2.metric('χ²', f'{result.chi_square:.3e}',
                help='lmfit 內部 χ² (殘差平方和)')
    col3.metric('變數參數', result.n_param)
    col4.metric('Function evals', result.n_iter,
                help='lmfit 的 nfev = 函式呼叫次數（不是 LM 迭代）')

    # WVASE MSE 解讀提示
    if result.mse < 1.0:
        st.success(f'✓ MSE = {result.mse:.4e} — 通常 WVASE MSE < 1 視為很好的擬合')
    elif result.mse < 10:
        st.info(f'MSE = {result.mse:.4e} — 中等擬合品質，可考慮加振盪器或放寬 bounds')
    else:
        st.warning(f'⚠️ MSE = {result.mse:.4e} 偏大 — 模型可能不對，或初始值離真值太遠')

    # ---- Ψ, Δ 對比圖 ----
    st.subheader('📊 Ψ, Δ 擬合結果')
    fig = make_subplots(rows=1, cols=2, subplot_titles=('Ψ (deg)', 'Δ (deg)'))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    for j, ang in enumerate(result.angles):
        c = colors[j % len(colors)]
        fig.add_trace(go.Scatter(x=result.wavelength, y=result.psi_meas[:, j],
                                 name=f'量測 AOI={ang}°', mode='markers',
                                 marker=dict(size=4, color=c)), row=1, col=1)
        fig.add_trace(go.Scatter(x=result.wavelength, y=result.psi_fit[:, j],
                                 name=f'擬合 AOI={ang}°', mode='lines',
                                 line=dict(color=c, width=2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=result.wavelength, y=result.delta_meas[:, j],
                                 mode='markers', marker=dict(size=4, color=c),
                                 showlegend=False), row=1, col=2)
        fig.add_trace(go.Scatter(x=result.wavelength, y=result.delta_fit[:, j],
                                 mode='lines', line=dict(color=c, width=2),
                                 showlegend=False), row=1, col=2)
    fig.update_xaxes(title_text='Wavelength (nm)')
    fig.update_layout(height=400, hovermode='x unified')
    st.plotly_chart(fig, use_container_width=True)

    # ---- T 對比 ----
    if result.T_meas is not None and result.T_fit is not None:
        st.subheader('📊 穿透 T 擬合結果')
        figT = go.Figure()
        figT.add_trace(go.Scatter(x=result.wavelength, y=result.T_meas,
                                  name='量測', mode='markers', marker=dict(size=4)))
        figT.add_trace(go.Scatter(x=result.wavelength, y=result.T_fit,
                                  name='擬合', mode='lines', line=dict(width=2)))
        figT.update_layout(xaxis_title='Wavelength (nm)', yaxis_title='T',
                           height=300, hovermode='x unified')
        st.plotly_chart(figT, use_container_width=True)

    # ---- 薄膜光學常數 ----
    from ellipsometry.core.tmm_calc import pseudo_epsilon
    from ellipsometry.core.units import nm_to_eV

    # ---- X 軸單位切換 ----
    col_title, col_unit = st.columns([3, 1])
    with col_title:
        st.subheader('📊 光學常數')
    with col_unit:
        x_unit = st.radio(
            'X 軸單位', options=['nm', 'eV'],
            index=0, horizontal=True,
            label_visibility='collapsed', key='_x_unit',
        )

    # 薄膜（第二層）
    film_layer = result.layers[1]
    wl_arr = result.wavelength
    n_f, k_f = film_layer.material.n_k(wl_arr)
    eps_f = film_layer.material.epsilon(wl_arr)
    E_arr = nm_to_eV(wl_arr)

    if x_unit == 'nm':
        X_arr, x_label = wl_arr, 'Wavelength (nm)'
    else:
        X_arr, x_label = E_arr, 'Energy (eV)'

    tab_nk, tab_eps_film, tab_pseudo = st.tabs([
        '薄膜 n, k', '薄膜 ε₁, ε₂', '量測 <ε> (pseudo)',
    ])

    with tab_nk:
        fig_nk = make_subplots(rows=1, cols=2, subplot_titles=('n', 'k'))
        fig_nk.add_trace(go.Scatter(x=X_arr, y=n_f, name='n',
                                     line=dict(width=2)), row=1, col=1)
        fig_nk.add_trace(go.Scatter(x=X_arr, y=k_f, name='k',
                                     line=dict(width=2, color='#d62728')), row=1, col=2)
        fig_nk.update_xaxes(title_text=x_label)
        fig_nk.update_layout(height=380, hovermode='x unified')
        st.plotly_chart(fig_nk, use_container_width=True)

    with tab_eps_film:
        fig_eps = make_subplots(rows=1, cols=2, subplot_titles=('ε₁', 'ε₂'))
        fig_eps.add_trace(go.Scatter(x=X_arr, y=eps_f.real, name='ε₁',
                                      line=dict(width=2)), row=1, col=1)
        fig_eps.add_trace(go.Scatter(x=X_arr, y=eps_f.imag, name='ε₂',
                                      line=dict(width=2, color='#d62728')), row=1, col=2)
        fig_eps.update_xaxes(title_text=x_label)
        fig_eps.update_layout(height=380, hovermode='x unified',
                              title='薄膜真實介電函數（從擬合模型）')
        st.plotly_chart(fig_eps, use_container_width=True)

    with tab_pseudo:
        st.caption('偽介電函數 <ε> = 假設樣品是半無限均勻體反算的 ε。'
                   '對薄膜+基板樣品**不是真實薄膜 ε**，但形狀與峰位置可信，'
                   '用於決定振盪器數量。')
        fig_pe = make_subplots(rows=1, cols=2, subplot_titles=('<ε₁>', '<ε₂>'))
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
        for j, ang in enumerate(result.angles):
            eps_p = pseudo_epsilon(result.psi_meas[:, j], result.delta_meas[:, j],
                                   ang, convention='tmm')
            c = colors[j % len(colors)]
            fig_pe.add_trace(go.Scatter(x=X_arr, y=eps_p.real,
                                         name=f'AOI={ang}°', line=dict(color=c)),
                              row=1, col=1)
            fig_pe.add_trace(go.Scatter(x=X_arr, y=eps_p.imag,
                                         name=f'AOI={ang}°', line=dict(color=c),
                                         showlegend=False), row=1, col=2)
        fig_pe.update_xaxes(title_text=x_label)
        fig_pe.update_layout(height=380, hovermode='x unified')
        st.plotly_chart(fig_pe, use_container_width=True)

    # ---- 擬合公式（依層顯示模型公式）----
    from ellipsometry.core.dispersion import (
        Pointwise, Constant, Cauchy, Sellmeier, Lorentz, Drude,
        DrudeLorentz, TaucLorentz, Gaussian, GenOsc, PolynomialNK,
    )

    def describe_layer(idx: int, layer):
        """產生單層的公式 + 參數描述（markdown）"""
        mat = layer.material
        lines = [f'**Layer {idx}: `{layer.name}`** — thickness = '
                 f'{layer.thickness_nm:.4g} nm '
                 f'({"coherent" if layer.coherent else "incoherent"})']

        if isinstance(mat, Pointwise):
            lines.append(f'- **Pointwise**: 從表插值（{mat.name}, method={mat.method}）')
        elif isinstance(mat, Constant):
            lines.append(f'- **Constant**: n + ik = {mat.n} + {mat.k}i')
        elif isinstance(mat, Cauchy):
            lines.append(f'- **Cauchy**: $n(\\lambda) = A + B/\\lambda^2 + C/\\lambda^4$')
            lines.append(f'  - A={mat.A}, B={mat.B}, C={mat.C}  (λ in μm)')
        elif isinstance(mat, Sellmeier):
            lines.append(f'- **Sellmeier**: $n^2-1 = \\sum_i B_i\\lambda^2/(\\lambda^2-C_i^2)$')
            lines.append(f'  - coefficients = {mat.coefficients}')
        elif isinstance(mat, Drude):
            lines.append(f'- **Drude**: $\\varepsilon = \\varepsilon_\\infty - \\omega_p^2/(E^2+i\\Gamma E)$')
            lines.append(f'  - ε∞={mat.eps_inf}, ωp={mat.omega_p} eV, Γ={mat.gamma} eV')
        elif isinstance(mat, DrudeLorentz):
            lines.append(f'- **Drude-Lorentz**: $\\varepsilon = \\varepsilon_\\infty + \\text{{Drude}} + \\sum_k \\text{{Lorentz}}_k$')
            lines.append(f'  - ε∞ = {mat.eps_inf}')
            if mat.drude:
                lines.append(f'  - Drude: ωp={mat.drude["omega_p"]} eV, Γ={mat.drude["gamma"]} eV')
            for i, osc in enumerate(mat.lorentz):
                lines.append(f'  - Lorentz #{i+1}: A={osc.get("A")}, '
                             f'E0={osc.get("E0")} eV, γ={osc.get("gamma")} eV')
        elif isinstance(mat, GenOsc):
            lines.append(f'- **GenOsc** (WVASE-style):')
            lines.append(f'  $\\varepsilon(E) = \\varepsilon_\\infty^{{offset}} + \\text{{poles}} + \\sum_i \\text{{osc}}_i(E)$')
            lines.append(f'  - ε∞ offset = {mat.e1_offset}')
            if mat.Egap:
                lines.append(f'  - Egap = {mat.Egap} eV')
            if mat.uv_pole:
                lines.append(f'  - UV pole: pos={mat.uv_pole.position} eV, A={mat.uv_pole.A} eV²')
            if mat.ir_pole:
                lines.append(f'  - IR pole: pos={mat.ir_pole.position} eV, A={mat.ir_pole.A} eV²')
            for i, osc in enumerate(mat.oscillators):
                if not osc.active:
                    continue
                if osc.type == 'drude':
                    lines.append(f'  - Osc #{i+1} **Drude**: $-\\text{{Amp}}/(E^2+i\\text{{Br}}E)$, '
                                 f'Amp={osc.amp:.4g}, Br={osc.br:.4g}')
                elif osc.type == 'lorentz':
                    lines.append(f'  - Osc #{i+1} **Lorentz**: $A\\cdot E_n^2/(E_n^2-E^2-iBrE)$, '
                                 f'A={osc.amp:.4g}, En={osc.en:.4g}, Br={osc.br:.4g}')
                elif osc.type == 'gaussian':
                    lines.append(f'  - Osc #{i+1} **Gaussian**: $A\\cdot\\exp(-((E-E_n)/\\sigma)^2)$ + KK, '
                                 f'A={osc.amp:.4g}, En={osc.en:.4g}, Br={osc.br:.4g}')
                elif osc.type == 'tauc_lorentz':
                    lines.append(f'  - Osc #{i+1} **Tauc-Lorentz**: '
                                 f'A={osc.amp:.4g}, En={osc.en:.4g}, Br={osc.br:.4g}, Eg={osc.Eg:.4g}')
                else:
                    lines.append(f'  - Osc #{i+1} {osc.type}: amp={osc.amp:.4g}, en={osc.en:.4g}, br={osc.br:.4g}')
        elif isinstance(mat, PolynomialNK):
            lines.append(f'- **PolynomialNK** (degree {len(mat.n_coeffs)-1}):')
            lines.append(f'  $n(E) = \\sum a_i E^i$, $k(E) = \\sum b_i E^i$')
            lines.append(f'  - n_coeffs = {[round(c, 4) for c in mat.n_coeffs]}')
            lines.append(f'  - k_coeffs = {[round(c, 4) for c in mat.k_coeffs]}')
        return '\n'.join(lines)

    st.subheader('📐 擬合公式')
    with st.container(border=True):
        for i, ly in enumerate(result.layers):
            st.markdown(describe_layer(i, ly))
            if i < len(result.layers) - 1:
                st.markdown('---')

    # ---- 參數表 ----
    st.subheader('📋 最佳化參數')

    def parse_param_name(pname: str) -> tuple:
        """L1__thickness → (Layer 1, thickness, unit, osc_type)
           L1__oscillators_0__amp → (Layer 1, oscillators[0].amp, unit, osc_type)
        """
        if pname.startswith('MO__'):
            key = pname[4:]
            return ('Model options', key, '°' if key == 'angle_offset' else '', None)
        if not pname.startswith('L'):
            return ('?', pname, '', None)
        try:
            li_str, rest = pname[1:].split('__', 1)
            li = int(li_str)
            human = rest.replace('__', '.')
            import re
            human = re.sub(r'_(\d+)', r'[\1]', human)
            layer_name = result.layers[li].name if li < len(result.layers) else f'L{li}'

            # 推單位
            unit = ''
            osc_type = None
            if 'thickness' in rest:
                unit = 'nm'
            elif rest == 'e1_offset' or 'eps_inf' in rest:
                unit = ''
            elif 'egap' in rest.lower() or rest.endswith('Eg'):
                unit = 'eV'
            elif 'omega_p' in rest or rest.endswith('en'):
                unit = 'eV'
            elif rest.endswith('gamma') or rest.endswith('br'):
                unit = 'eV'
            elif rest.endswith('amp'):
                # Drude amp 是 eV²，其他是無單位
                m = re.match(r'oscillators\[(\d+)\]\.amp', human)
                if m and li < len(result.layers):
                    mat = result.layers[li].material
                    if hasattr(mat, 'oscillators'):
                        idx = int(m.group(1))
                        if idx < len(mat.oscillators):
                            osc_type = mat.oscillators[idx].type
                            unit = 'eV²' if osc_type == 'drude' else ''

            return (layer_name, human, unit, osc_type)
        except Exception:
            return ('?', pname, '', None)

    def fmt(x, n=2):
        """格式化：預設小數點後 2 位；極小或極大值改 scientific"""
        if x is None:
            return '—'
        try:
            xv = float(x)
        except Exception:
            return str(x)
        if not np.isfinite(xv):
            return '—'
        ax = abs(xv)
        if ax == 0:
            return f'{0:.{n}f}'
        if ax < 0.005 or ax >= 1e5:
            return f'{xv:.2e}'
        return f'{xv:.{n}f}'

    rows = []
    for pname, val in result.params.items():
        se = result.params_stderr.get(pname)
        layer_name, human_param, unit, _ = parse_param_name(pname)
        try:
            lmfit_p = result._lmfit_result.params[pname]
            lo, hi = lmfit_p.min, lmfit_p.max
            vary = lmfit_p.vary
        except Exception:
            lo = hi = float('nan'); vary = True

        rel_unc = (se / abs(val) * 100) if (se and val) else None

        rows.append({
            'Layer': layer_name,
            'Parameter': human_param,
            'Value': fmt(val),
            'Unit': unit if unit else '—',
            '± Uncertainty': fmt(se),
            'Rel %': f'{rel_unc:.2f}%' if rel_unc is not None else '—',
            '± 90% (WVASE)': fmt((result.params_fom90 or {}).get(pname)),
            '± 90% 統計誤差': fmt((result.params_stat90 or {}).get(pname)),
            'Bound Lo': fmt(lo) if np.isfinite(lo) else '−∞',
            'Bound Hi': fmt(hi) if np.isfinite(hi) else '+∞',
            'Fit?': '✓' if vary else 'fixed',
        })
    df_params = pd.DataFrame(rows)
    st.dataframe(df_params, use_container_width=True, hide_index=True)
    st.caption(f'MSE = {result.mse:.4g}　MSE0 (M = 0) = {result.mse0:.4g}　'
               f'引擎 {result.engine}' + (f'，停止原因 {result.stop_reason}'
                                         if result.stop_reason else ''))

    # WVASE Fit|Stats：兩參數相關係數矩陣（|S| 接近 1 表示強相關）
    if getattr(result, 'correlation', None) is not None and len(result.corr_names) > 1:
        with st.expander('🔗 參數相關係數矩陣（WVASE Fit|Stats）'):
            labels = [' '.join(parse_param_name(n)[:2]) for n in result.corr_names]
            df_corr = pd.DataFrame(result.correlation, index=labels, columns=labels)
            st.dataframe(df_corr.style.format('{:.3f}').background_gradient(
                cmap='RdBu_r', vmin=-1, vmax=1), use_container_width=True)
    if getattr(result, 'global_results', None):
        with st.expander(f'🌐 Global fit 起點結果（{len(result.global_results)} 個，MSE 由小到大）'):
            st.dataframe(pd.DataFrame([{'MSE (optimizer)': m, **p}
                                       for m, p in result.global_results[:50]]),
                         use_container_width=True, hide_index=True)

    # 提供下載
    st.download_button(
        '📥 下載參數表 (csv)',
        data=df_params.to_csv(index=False),
        file_name='fit_parameters.csv', mime='text/csv',
    )

    # ---- 下載結果 ----
    st.subheader('💾 下載')
    col_a, col_b, col_c = st.columns(3)

    # 1. config
    with col_a:
        cfg_yaml = yaml.dump(st.session_state.last_config, allow_unicode=True,
                             default_flow_style=False)
        st.download_button('📄 下載 config.yaml', data=cfg_yaml,
                           file_name='fit_config.yaml', mime='text/yaml')

    # 2. nk 表（用前面已算好的 n_f, k_f, eps_f, E_arr）
    with col_b:
        nk_df = pd.DataFrame({
            'wavelength_nm': result.wavelength,
            'energy_eV': E_arr,
            'n': n_f,
            'k': k_f,
            'eps1': eps_f.real,
            'eps2': eps_f.imag,
        })
        st.download_button('📊 下載 n,k,ε 表 (csv)',
                           data=nk_df.to_csv(index=False),
                           file_name=f'{film_layer.name}_nk.csv', mime='text/csv')

    # 3. 擬合曲線
    with col_c:
        fit_rows = []
        for j, a in enumerate(result.angles):
            for i, wl in enumerate(result.wavelength):
                fit_rows.append({
                    'wavelength_nm': wl, 'aoi_deg': a,
                    'psi_meas': result.psi_meas[i, j], 'psi_fit': result.psi_fit[i, j],
                    'delta_meas': result.delta_meas[i, j], 'delta_fit': result.delta_fit[i, j],
                })
        fit_df = pd.DataFrame(fit_rows)
        st.download_button('📈 下載擬合曲線 (csv)', data=fit_df.to_csv(index=False),
                           file_name='fit_curves.csv', mime='text/csv')

# 頁腳
st.markdown('---')
st.caption('Ellipsometry Fit Tool · Powered by lmfit + tmm + Streamlit · '
           f'材料庫: {len(AVAILABLE_MATERIALS)} 個')
