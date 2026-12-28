"""本機曲線圖追蹤模組（webapp/digitize.js）單元測試與 HTML/打包整合檢查"""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / 'webapp'


@pytest.mark.skipif(shutil.which('node') is None, reason='需要 node')
def test_digitize_core_homography_red_exclusion_and_dp():
    """合成帶摩爾紋、紅色 Model Fit 與暗綠虛線實驗曲線的傾斜圖框，驗證拉正與追蹤精度"""
    script = r"""
const D = require(process.argv[1]);
const W = 500, H = 320;
const rgba = new Uint8ClampedArray(W * H * 4);
// 灰白背景 + 垂直 LCD 摩爾紋（週期 3 px，振幅 ±18）
for (let y = 0; y < H; y++) {
  for (let x = 0; x < W; x++) {
    const moire = (x % 3 === 0) ? -18 : (x % 3 === 1 ? 14 : 4);
    const v = Math.max(0, Math.min(255, 225 + moire));
    const i = (y * W + x) * 4;
    rgba[i] = v; rgba[i+1] = v; rgba[i+2] = v; rgba[i+3] = 255;
  }
}
function setPx(x, y, r, g, b) {
  x = Math.round(x); y = Math.round(y);
  if (x < 0 || x >= W || y < 0 || y >= H) return;
  const i = (y * W + x) * 4;
  rgba[i] = r; rgba[i+1] = g; rgba[i+2] = b; rgba[i+3] = 255;
}
function drawLine(p0, p1, r, g, b) {
  const n = Math.ceil(Math.hypot(p1[0]-p0[0], p1[1]-p0[1]) * 2);
  for (let k = 0; k <= n; k++) {
    const t = k / n;
    setPx(p0[0] + (p1[0]-p0[0])*t, p0[1] + (p1[1]-p0[1])*t, r, g, b);
  }
}
// 輕微傾斜的黑框 [TL, TR, BR, BL]
const trueQuad = [[72, 42], [438, 48], [430, 276], [78, 270]];
drawLine(trueQuad[0], trueQuad[1], 30, 30, 30);
drawLine(trueQuad[1], trueQuad[2], 30, 30, 30);
drawLine(trueQuad[2], trueQuad[3], 30, 30, 30);
drawLine(trueQuad[3], trueQuad[0], 30, 30, 30);

// 透過 Homography 畫兩條線：
// 1) 鮮紅 Model Fit（高位置 yFrac = 0.78，必須被排除）
// 2) 暗綠虛線實驗曲線（yFrac = 0.25 + 0.35 * xFrac）
const RW = 400, RH = 240;
const Hmat = D.computeHomography(trueQuad, RW, RH);
const mapPt = (u, v) => {
  const den = Hmat[6]*u + Hmat[7]*v + 1;
  return [(Hmat[0]*u + Hmat[1]*v + Hmat[2])/den, (Hmat[3]*u + Hmat[4]*v + Hmat[5])/den];
};
for (let u = 8; u < RW - 8; u++) {
  const xf = u / (RW - 1);
  // 紅線 Model Fit（實線）
  const vRed = (1 - 0.78) * (RH - 1);
  const [rx, ry] = mapPt(u, vRed);
  setPx(rx, ry, 210, 45, 45); setPx(rx, ry+1, 210, 45, 45);
  // 暗綠虛線實驗曲線（每 6 px 畫 3 px）
  if ((u % 6) < 3) {
    const yfExp = 0.25 + 0.35 * xf;
    const vExp = (1 - yfExp) * (RH - 1);
    const [ex, ey] = mapPt(u, vExp);
    setPx(ex, ey, 45, 65, 45); setPx(ex, ey+1, 45, 65, 45);
  }
}

const detQuad = D.detectPlotQuad(rgba, W, H);
const maxCornerErr = Math.max(...trueQuad.map((p, i) => Math.hypot(p[0]-detQuad[i][0], p[1]-detQuad[i][1])));
const rect = D.rectifyImage(rgba, W, H, detQuad, RW, RH);
const dark = D.buildDarknessMap(rect, RW, RH, {excludeRed: true});
const traced = D.traceCurveDP(dark, RW, RH, {nSamples: 40});
let sq = 0, cnt = 0;
for (const pt of traced.points) {
  if (pt.xFrac < 0.08 || pt.xFrac > 0.92) continue;
  const truth = 0.25 + 0.35 * pt.xFrac;
  sq += (pt.yFrac - truth) ** 2; cnt++;
}
const rmse = Math.sqrt(sq / Math.max(1, cnt));
console.log(JSON.stringify({maxCornerErr, nPts: traced.points.length, rmse}));
"""
    out = subprocess.check_output([shutil.which('node'), '-e', script, str(WEB / 'digitize.js')], text=True, encoding='utf-8')
    res = json.loads(out)
    assert res['maxCornerErr'] < 5.0, res
    assert res['nPts'] >= 30, res
    assert res['rmse'] < 0.03, res


def test_digitize_wiring_in_webapp():
    html = (WEB / 'index.html').read_text(encoding='utf-8')
    for tok in ('digitize.js', 'id="btnDigitize"', 'id="digDlg"', 'id="digRectCvs"',
                'id="digQuadCvs"', 'id="digExRed"', 'digShrink(bmp', 'id="imgSpeed"', "addEventListener('paste'"):
        assert tok in html
    assert 'digitize.js' in (WEB / 'build_bundle.py').read_text(encoding='utf-8')
    assert 'digitize.js' in (WEB / 'desktop.py').read_text(encoding='utf-8')


# 多角度曲線交叉的回歸測試：用公開範例 webapp/demo_R.dat（40 nm 膜 / 藍寶石，模擬資料）畫出 WVASE 風格的
# 「手機照」：三個角度各一種顏色的虛線、略為傾斜、有雜訊；可選在上面疊一條紅色 Model Fit。
# 65° 與 75° 的 Ψ 在 1000–1450 nm 交叉，三條 Δ 在 600 nm 附近交叉。舊版只看亮度，交叉處會跳到隔壁那條線。
_MULTI_SCRIPT = r"""
const D = require(process.argv[1]);
const fs = require('fs');
const [kind, redFit, extraLam] = [process.argv[3], process.argv[4] === '1', +process.argv[5] || 0];
const data = {65: [], 70: [], 75: []};
for (const l of fs.readFileSync(process.argv[2], 'utf8').split('\n')) {
  const r = l.trim().split(/\s+/).map(Number);
  if (r.length >= 4 && data[r[1]]) data[r[1]].push([r[0], kind === 'psi' ? r[2] : r[3]]);
}
const interp = (d, x) => { for (let i = 1; i < d.length; i++) if (d[i][0] >= x) {
  const [x0, y0] = d[i - 1], [x1, y1] = d[i]; return y0 + (y1 - y0) * (x - x0) / (x1 - x0); } return NaN; };
const [Y0, Y1] = kind === 'psi' ? [5, 35] : [50, 350];
const X0 = 300, X1 = 2100;
const W = 1000, H = 670, rgba = new Uint8ClampedArray(W * H * 4);
let seed = 7; const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
  const v = 235 - 20 * x / W + 8 * y / H + (rnd() - 0.5) * 14, i = (y * W + x) * 4;
  rgba[i] = v; rgba[i + 1] = v - 2; rgba[i + 2] = v - 5; rgba[i + 3] = 255;
}
const quad = [[150, 128], [905, 108], [890, 528], [136, 524]];
const RW = 760, RH = 400, Hm = D.computeHomography(quad, RW, RH);
const map = (u, v) => { const den = Hm[6] * u + Hm[7] * v + 1;
  return [(Hm[0] * u + Hm[1] * v + Hm[2]) / den, (Hm[3] * u + Hm[4] * v + Hm[5]) / den]; };
const blend = (x, y, c, a) => { x = Math.round(x); y = Math.round(y); if (x < 0 || y < 0 || x >= W || y >= H) return;
  const i = (y * W + x) * 4; for (let k = 0; k < 3; k++) rgba[i + k] = rgba[i + k] * (1 - a) + c[k] * a; };
const stroke = (fy, c, wpx, dash) => { for (let u = 0; u < RW; u += 0.5) {
  if (dash && (u % 14) >= 8) continue;
  const lam = X0 + (X1 - X0) * u / (RW - 1), val = fy(lam); if (!isFinite(val)) continue;
  const v = (1 - (val - Y0) / (Y1 - Y0)) * (RH - 1);
  for (let t = -wpx; t <= wpx; t += 0.5) { const [x, y] = map(u, v + t); blend(x, y, c, Math.abs(t) > wpx - 0.6 ? 0.45 : 0.95); } } };
for (let u = 0; u < RW; u++) { stroke(() => NaN); }
// 圖框
for (let k = 0; k < 4; k++) { const p = quad[k], q = quad[(k + 1) % 4];
  for (let t = 0; t <= 1; t += 0.0008) for (const d of [-1, 0, 1]) blend(p[0] + (q[0] - p[0]) * t + (k % 2 ? d : 0), p[1] + (q[1] - p[1]) * t + (k % 2 ? 0 : d), [25, 25, 25], 0.9); }
const COL = {65: [26, 156, 58], 70: [31, 79, 209], 75: [122, 43, 181]};
for (const a of [65, 70, 75]) stroke((l) => interp(data[a], l), COL[a], 1.3, true);
if (redFit) for (const a of [65, 70, 75]) stroke((l) => interp(data[a], l) + (Y1 - Y0) * 0.002, [230, 30, 40], 0.9, false);

const det = D.detectPlotQuad(rgba, W, H);
const rect = D.rectifyImage(rgba, W, H, det, 600, 360);
const dark = D.buildDarknessMap(rect, 600, 360, {excludeRed: true});
const darkAll = D.buildDarknessMap(rect, 600, 360, {excludeRed: false});
const lams = kind === 'psi' ? [1800, 700] : [1800, 1000];
if (extraLam) lams.push(extraLam);
const excl = [], out = {};
for (const a of [65, 70, 75]) {
  const guides = lams.map((l) => ({x: (l - X0) / (X1 - X0) * 600, y: (1 - (interp(data[a], l) - Y0) / (Y1 - Y0)) * 360}));
  const res = D.traceGuidedCurve(dark, darkAll, rect, 600, 360, guides, {excludeBand: excl});
  excl.push(res.points);
  let se = 0, n = 0;
  for (const p of res.points) { const lam = X0 + p.xFrac * (X1 - X0); if (lam < 340 || lam > 1990) continue;  // 300 nm 起點貼著 Y 軸、斜率極陡，不計
    se += (Y0 + p.yFrac * (Y1 - Y0) - interp(data[a], lam)) ** 2; n++; }
  out[a] = {rms: Math.sqrt(se / Math.max(1, n)), n, red: !!res.usedRedLine, color: !!res.color};
}
console.log(JSON.stringify(out));
"""


def _trace_multi(kind, red_fit, extra_lam=0):
    out = subprocess.check_output(
        [shutil.which('node'), '-e', _MULTI_SCRIPT, str(WEB / 'digitize.js'), str(WEB / 'demo_R.dat'),
         kind, '1' if red_fit else '0', str(extra_lam)], text=True, encoding='utf-8')
    return {int(k): v for k, v in json.loads(out).items()}


@pytest.mark.skipif(shutil.which('node') is None, reason='需要 node')
@pytest.mark.parametrize('kind,red_fit,extra,tol', [
    ('psi', False, 0, 0.6),       # Ψ 範圍 30°：RMS < 0.6°
    ('delta', False, 0, 4.0),     # Δ 範圍 300°：RMS < 4°
    ('psi', True, 1200, 0.8),     # 實驗虛線被紅色 Model Fit 蓋住：改追紅線；交叉附近多點一下
    ('delta', True, 0, 4.0),
])
def test_digitize_multi_angle_crossing_curves(kind, red_fit, extra, tol):
    res = _trace_multi(kind, red_fit, extra)
    for a, r in res.items():
        assert r['n'] >= 60, (a, r)
        assert r['rms'] < tol, (kind, red_fit, a, r, res)
    if not red_fit:
        assert all(r['color'] for r in res.values()), res   # 有顏色的虛線要用顏色分開


# 自動判斷追 fit 線或追數據：合成的 WVASE 風格圖。實驗虛線全部同一種暗綠色（分不出角度），Model Fit 是淡紅細線。
# off = 數據和 fit 線的距離（佔 Y 軸比例）；0 = 高度重合。
_AUTO_SCRIPT = r"""
const D = require(process.argv[1]);
const {kind, off, clicks, far} = JSON.parse(process.argv[2]);
const W = 600, H = 360, rgba = new Uint8ClampedArray(W * H * 4);
let seed = 11; const rnd = () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
  const v = 185 + 12 * x / W + (x % 3 - 1) * 5 + (rnd() - 0.5) * 8, i = (y * W + x) * 4;
  rgba[i] = v + 2; rgba[i + 1] = v; rgba[i + 2] = v - 6; rgba[i + 3] = 255;
}
const blend = (x, y, c, a) => { y = Math.round(y); if (y < 0 || y >= H) return;
  const i = (y * W + x) * 4; for (let k = 0; k < 3; k++) rgba[i + k] = rgba[i + k] * (1 - a) + c[k] * a; };
// 角度間會交叉的三條（multi）或單條穿透（T）
const sat = (x, a, b, t) => a + b * (1 - Math.exp(-x / t));
const fits = kind === 'T' ? [(x) => 0.12 + 0.75 * Math.exp(-x / 0.12)]
  : [(x) => sat(x, 0.10, 0.82, 0.12), (x) => sat(x, 0.14, 0.66, 0.12), (x) => sat(x, 0.30, 0.34, 0.08)];
const dataOf = (f, i) => (x) => f(x) + (far && i === 0 ? off : far ? 0 : off * Math.min(1, x / 0.3));
const X1 = 566;
fits.forEach((f, i) => { const g = dataOf(f, i), dash = [6, 12, 9][i], gap = [5, 5, 9][i];
  const col = (fn, x) => { const y = (1 - fn(x / (W - 1))) * (H - 1), y2 = (1 - fn((x + 1) / (W - 1))) * (H - 1);
    return [Math.min(y, y2), Math.max(y, y2)]; };
  for (let x = 1; x < X1; x++) { const [a, b] = col(f, x);
    const onDash = x % (dash + gap) < dash;
    if (!(onDash && Math.abs(g(x / (W - 1)) - f(x / (W - 1))) < 1e-9))
      for (let y = a; y <= b + 0.5; y++) blend(x, y, [165, 70, 55], 0.75);   // fit 線
    if (onDash) { const [c, d] = col(g, x); for (let y = c; y <= d + 0.5; y++) blend(x, y, [70, 105, 80], 0.8); } } });
const dark = D.buildDarknessMap(rgba, W, H, {excludeRed: true}), all = D.buildDarknessMap(rgba, W, H, {excludeRed: false});
const excl = [], out = [];
fits.forEach((f, i) => { const g = dataOf(f, i);
  const guides = clicks.map((x) => ({x: x * (W - 1), y: (1 - g(x)) * (H - 1)}));
  const r = D.traceGuidedCurve(dark, all, rgba, W, H, guides, {excludeBand: excl}); excl.push(r.points);
  let sd = 0, sf = 0, n = 0;
  for (const p of r.points) { if (p.xFrac < 0.06 || p.xFrac > 0.93) continue;
    sd += (p.yFrac - g(p.xFrac)) ** 2; sf += (p.yFrac - f(p.xFrac)) ** 2; n++; }
  out.push({fit: r.usedRedLine, dData: Math.sqrt(sd / n), dFit: Math.sqrt(sf / n), n, overlap: r.overlap}); });
console.log(JSON.stringify(out));
"""


def _trace_auto(**kw):
    out = subprocess.check_output([shutil.which('node'), '-e', _AUTO_SCRIPT, str(WEB / 'digitize.js'),
                                   json.dumps({'far': False, **kw})], text=True, encoding='utf-8')
    return json.loads(out)


@pytest.mark.skipif(shutil.which('node') is None, reason='需要 node')
@pytest.mark.parametrize('kind,clicks', [('multi', [0.25, 0.8]), ('T', []), ('T', [0.5])])
def test_auto_follows_fit_line_when_it_coincides_with_data(kind, clicks):
    for r in _trace_auto(kind=kind, off=0, clicks=clicks):
        assert r['fit'] is True, r
        assert r['n'] >= 60 and r['dFit'] < 0.012, r


@pytest.mark.skipif(shutil.which('node') is None, reason='需要 node')
@pytest.mark.parametrize('kind,off,clicks', [
    ('T', 0.02, []), ('T', 0.02, [0.5]),   # 差約 7 px，像實際穿透圖的長波長段
    ('T', 0.12, []), ('T', 0.12, [0.5]),   # 差很遠：不能因為紅線附近沒有數據就當成重合
    ('T', -0.03, [0.3, 0.8]),
    ('multi', -0.03, [0.25, 0.8]),
])
def test_auto_follows_data_when_fit_line_is_apart(kind, off, clicks):
    for r in _trace_auto(kind=kind, off=off, clicks=clicks):
        assert r['fit'] is False, r
        assert r['dData'] < 0.012 and r['dData'] < 0.5 * r['dFit'], r


@pytest.mark.skipif(shutil.which('node') is None, reason='需要 node')
def test_auto_decides_for_each_curve_separately():
    """同一張圖只有第一條的 fit 不準：那一條追數據，另外兩條追 fit 線"""
    res = _trace_auto(kind='multi', off=0.05, clicks=[0.3, 0.8], far=True)
    assert [r['fit'] for r in res] == [False, True, True], res
    assert all(r['dData'] < 0.015 for r in res), res
