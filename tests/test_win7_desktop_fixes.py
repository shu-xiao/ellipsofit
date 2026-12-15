"""回歸測試：桌面版審查修正與 Win7 離線版前置項目"""
from __future__ import annotations

import http.client
import json
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / 'webapp'
for _p in (str(ROOT), str(WEB)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def test_register_material_utf8_bom_csv(tmp_path):
    """P1-1: 含 UTF-8 BOM 的自訂材料 CSV 應能正常載入（webapi 與 MaterialLibrary）"""
    import webapi

    csv_path = tmp_path / 'bom_mat.csv'
    csv_path.write_bytes(b'\xef\xbb\xbfwavelength_nm,n,k\n400,1.50,0.01\n500,1.49,0.005\n600,1.48,0.002\n')
    out = json.loads(webapi.register_material('bom_test_mat', str(csv_path)))
    assert out['name'] == 'bom_test_mat'


def test_wide_format_sort_independent_sigmas(tmp_path):
    """P1-2: 寬格式未排序波長僅含 sigma_psi 或僅含 sigma_delta 時不崩潰且同步排序"""
    from ellipsometry.core.io import read_reflection

    p1 = tmp_path / 'only_spsi.csv'
    p1.write_text(
        'wavelength_nm,psi_70,delta_70,sigma_psi_70\n'
        '600,30,100,0.3\n'
        '400,25,90,0.1\n'
        '500,28,95,0.2\n',
        encoding='utf-8',
    )
    d1 = read_reflection(str(p1))
    assert np.allclose(d1.wavelength, [400, 500, 600])
    assert d1.sigma_psi is not None and d1.sigma_delta is None
    assert np.allclose(d1.sigma_psi[:, 0], [0.1, 0.2, 0.3])

    p2 = tmp_path / 'only_sdel.csv'
    p2.write_text(
        'wavelength_nm,psi_70,delta_70,sigma_del_70\n'
        '600,30,100,3.0\n'
        '400,25,90,1.0\n'
        '500,28,95,2.0\n',
        encoding='utf-8',
    )
    d2 = read_reflection(str(p2))
    assert np.allclose(d2.wavelength, [400, 500, 600])
    assert d2.sigma_psi is None and d2.sigma_delta is not None
    assert np.allclose(d2.sigma_delta[:, 0], [1.0, 2.0, 3.0])


def test_fitter_ndata_includes_depol():
    """P2-1: 開啟 Depol 擬合時 FitResult.n_data 應計入有效 depol 點數"""
    from ellipsometry.core.fitter import Fitter
    from ellipsometry.core.io import EllipsometryData
    from ellipsometry.core.tmm_calc import calculate, Layer
    from ellipsometry.core.dispersion import create_dispersion

    wl = np.linspace(400.0, 700.0, 11)
    angles = [65.0]
    sio2_spec = {'model': 'cauchy', 'params': {'A': 1.46, 'B': 0.003, 'C': 0.0}}
    si_spec = {'model': 'cauchy', 'params': {'A': 3.8, 'B': 0.05, 'C': 0.0}}
    air_spec = {'model': 'constant', 'params': {'n': 1.0, 'k': 0.0}}
    layers = [
        Layer('air', create_dispersion(air_spec), thickness_nm=np.inf),
        Layer('SiO2', create_dispersion(sio2_spec), thickness_nm=100.0),
        Layer('Si', create_dispersion(si_spec), thickness_nm=np.inf),
    ]
    calc = calculate(layers, wl, angles, compute_transmission=False, nonideal={'thickness_nonuniformity': 5.0})
    depol_pct = 100.0 * calc.depol
    data = EllipsometryData(
        wavelength=wl, angles=angles, psi=calc.psi, delta=calc.delta, depol=depol_pct,
    )
    cfg = {
        'layers': [
            {'name': 'SiO2', 'material': sio2_spec, 'thickness': 95.0, 'fit_thickness': True},
            {'name': 'Si', 'material': si_spec, 'thickness': 'infinite'},
        ],
        'model_options': {'thickness_nonuniformity': 5.0, 'fit_thickness_nonuniformity': True},
        'fit': {'max_iter': 10},
    }
    res = Fitter(cfg, data).fit(verbose=False, compute_stats=False)
    assert res.n_data == 3 * len(wl)


def test_desktop_post_validation_and_offline_plotly(tmp_path, monkeypatch):
    """P1-3, P1-4, Win7: Content-Length 驗證、body 檢查、離線 Plotly 與暫存目錄清理"""
    import desktop

    app = desktop.App(tmp_path)

    class _Placeholder(desktop.BaseHTTPRequestHandler):
        pass

    srv = ThreadingHTTPServer(('127.0.0.1', 0), _Placeholder)
    port = srv.server_address[1]
    srv.RequestHandlerClass = desktop.make_handler(app, port)
    srv.daemon_threads = True
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    auth = {'X-EF-Token': app.token, 'Content-Type': 'application/json'}

    def raw_post(path, headers, body=b''):
        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
        try:
            conn.putrequest('POST', path)
            conn.putheader('Host', f'127.0.0.1:{port}')
            for k, v in headers.items():
                conn.putheader(k, v)
            conn.endheaders(body)
            r = conn.getresponse()
            return r.status, r.read()
        finally:
            conn.close()

    try:
        # 非整數 Content-Length -> 400
        code, _ = raw_post('/api/start', {**auth, 'Content-Length': 'abc'})
        assert code == 400

        # 負數 Content-Length -> 400
        code, _ = raw_post('/api/start', {**auth, 'Content-Length': '-5'})
        assert code == 400

        # 超大 Content-Length -> 413
        code, _ = raw_post('/api/start', {**auth, 'Content-Length': str(desktop.MAX_BODY_BYTES + 1)})
        assert code == 413

        # 非 dict JSON body 到 /api/msg -> 400
        payload = b'[1, 2, 3]'
        code, _ = raw_post('/api/msg', {**auth, 'Content-Length': str(len(payload))}, payload)
        assert code == 400

        # 缺少 msg 鍵 -> 400
        payload = b'{"gen": 1}'
        code, _ = raw_post('/api/msg', {**auth, 'Content-Length': str(len(payload))}, payload)
        assert code == 400

        # 本地離線 plotly-basic.min.js 存在時回傳 200
        fake_here = tmp_path / 'fake_web'
        fake_here.mkdir()
        (fake_here / 'plotly-basic.min.js').write_text('window.Plotly={};', encoding='utf-8')
        monkeypatch.setattr(desktop, 'HERE', fake_here)
        conn = http.client.HTTPConnection('127.0.0.1', port, timeout=10)
        try:
            conn.request('GET', '/plotly-basic.min.js')
            r = conn.getresponse()
            assert r.status == 200
            assert b'window.Plotly' in r.read()
        finally:
            conn.close()

        # Backend.stop() 清理 upload_dir
        gen = app.start()
        b = app.get_backend(gen)
        udir = Path(b.upload_dir)
        assert udir.is_dir()
        b.stop()
        assert not udir.exists()
    finally:
        for b in list(app.backends.values()):
            b.stop()
        srv.shutdown()
        srv.server_close()


def test_index_html_chrome109_no_light_dark():
    """Win7 Chrome 109 相容：index.html 不應殘留 light-dark() CSS 函式"""
    html = (WEB / 'index.html').read_text(encoding='utf-8')
    assert 'light-dark(' not in html
